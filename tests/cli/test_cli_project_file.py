"""``mosaic export`` and ``mosaic import``."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import io
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import BinaryIO, Literal, NoReturn, get_args, override

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner, Result

from mosaic.byte_sizes import format_size
from mosaic.cli import app
from mosaic.cli._project_file import REASON_PHRASES, REFUSAL_KINDS, echo_report
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MANIFEST_VERSION
from mosaic.core.pipeline.dataset_lock import shared_dataset_lock
from mosaic.core.pipeline.graph import (
    driver_lease_path,
    plan_fingerprint,
    plan_with_cleanup,
    submit_request,
)
from mosaic.core.pipeline.graph.store import load_request, request_path
from mosaic.core.project_file import (
    ExportPlan,
    ExportResult,
    ImportResult,
    export_dataset,
    write,
)
from mosaic.core.project_file.documents import (
    LINK_TARGET,
    CopiedIn,
    DatasetIdentity,
    ExportRefusal,
    ImportRefusal,
    KeptReason,
    LeftOutReason,
    PlannedMember,
    ProjectHeader,
    Report,
)
from mosaic.runlog import JsonlRunLog, run_log_path
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    write_attempt,
    execution_id,
    INDEX_NAME,
    LOOSE,
    SPEED_OF_CONVERTED_STEP,
    assert_tree_unchanged,
    calms21_dataset,
    converting_recipe,
    exited_pid,
    exited_with,
    invoke_json,
    invoke_ok,
    key_append,
    make_dataset,
    register_trained_model,
    tree_snapshot,
    write_driver_lease,
    write_rows_file,
)

_UNREADABLE = "0" * 25 + "1"
_REFUSALS = TypeAdapter(list[dict[str, object]])
_DETAIL = TypeAdapter(dict[str, object])


def _export(ds: Dataset, out: Path, *flags: str) -> list[str]:
    return ["export", "-m", str(ds.manifest_path), "--out", str(out), *flags]


def _import(file: Path, out: Path, *flags: str) -> list[str]:
    return ["import", str(file), "--out", str(out), *flags]


def _run(args: list[str]) -> Result:
    return CliRunner().invoke(app, args)


def _dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    _ = (ds.base_dir / "features" / "notes.txt").write_text("hello")
    return ds


def _exported(ds: Dataset, tmp_path: Path) -> Path:
    out = tmp_path / "out.mosaic"
    _ = invoke_ok(_export(ds, out))
    return out


def _keys(result_type: type[ExportPlan | ExportResult | ImportResult]) -> set[str]:
    return {field.name for field in dataclasses.fields(result_type)}


# -- round trip ----------------------------------------------------------------


def test_an_export_and_an_import_round_trip(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    out = tmp_path / "out.mosaic"

    exported = invoke_ok(_export(ds, out))
    imported = invoke_ok(_import(out, tmp_path / "copy"))

    assert (tmp_path / "copy" / "features" / "notes.txt").read_text() == "hello"
    assert f"Wrote {out}" in exported.stdout
    assert str(tmp_path / "copy") in imported.stdout
    assert "Notes: 1" in exported.stdout
    assert "Notes: 1" in imported.stdout


def test_json_has_the_fields_of_each_result(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    out = tmp_path / "out.mosaic"

    planned = invoke_json(_export(ds, out, "--dry-run", "--json"))
    exported = invoke_json(_export(ds, out, "--json"))
    imported = invoke_json(_import(out, tmp_path / "copy", "--json"))

    assert set(planned) == _keys(ExportPlan) - {"members"}
    assert set(planned) == {"manifest", "report", "refusals", "files", "bytes"}
    assert set(exported) == _keys(ExportResult)
    assert exported["file"] == str(out)
    assert set(imported) == _keys(ImportResult)
    assert imported["manifest"] == str(tmp_path / "copy" / "dataset.yaml")
    assert imported["records_to"] is None


def test_out_is_required_for_a_dry_run(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    result = _run(["export", "-m", str(ds.manifest_path), "--dry-run"])

    assert result.exit_code == 2
    assert "--out" in result.stderr


# -- dry run -------------------------------------------------------------------


def _three_refusals(ds: Dataset) -> list[ExportRefusal]:
    """Uncommitted rows, a live driver and a link in a raw folder."""
    _ = write_rows_file(ds.base_dir, "1", [key_append("features/index.csv", "a")])
    _ = write_driver_lease(ds.base_dir, "01REQUEST", stale=False)
    (ds.base_dir / "tracks_raw" / "linked.csv").symlink_to(ds.manifest_path)
    return ["job_running", "uncommitted_rows", "raw_link"]


def test_a_dry_run_lists_every_refusal(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    reasons = _three_refusals(ds)
    out = tmp_path / "out.mosaic"
    before = tree_snapshot(ds.base_dir)

    as_json = _run(_export(ds, out, "--dry-run", "--json"))
    text = _run(_export(ds, out, "--dry-run"))

    payload = exited_with(as_json, 1)
    refusals = _REFUSALS.validate_python(payload["refusals"])
    assert [refusal["reason"] for refusal in refusals] == reasons
    assert text.exit_code == 1, text.stderr
    assert f"Refused: {len(reasons)}" in text.stdout
    for reason in reasons:
        assert f"  {REASON_PHRASES[reason]}: " in text.stdout
        assert reason not in text.stdout
    commit = f"mosaic runs commit -m {shlex.quote(str(ds.manifest_path))}"
    assert f"{commit} --batch batch" in text.stdout
    assert_tree_unchanged(ds.base_dir, before)
    assert not out.exists()


def test_a_dry_run_gives_the_sizes_and_writes_nothing(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    outside = tmp_path / "behind"
    outside.mkdir()
    _ = (outside / "data.bin").write_bytes(b"x" * 5000)
    (ds.base_dir / "features" / "linked").symlink_to(outside)
    out = tmp_path / "out.mosaic"
    before = tree_snapshot(ds.base_dir)

    result = invoke_ok(_export(ds, out, "--dry-run"))

    assert "Outside the dataset:" not in result.stdout
    assert "Copied in from outside the dataset: 1 file, 5.0 KB" in result.stdout
    line = f"dataset/features/linked from {os.path.realpath(outside)} (through a link)"
    assert line in result.stdout
    assert_tree_unchanged(ds.base_dir, before)
    assert not out.exists()


def test_a_long_section_is_cut(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    for number in range(25):
        link = ds.base_dir / "features" / f"gone{number:02}"
        link.symlink_to(tmp_path / "nothing")

    result = invoke_ok(_export(ds, tmp_path / "out.mosaic", "--dry-run"))

    assert "Left out: 25 files" in result.stdout
    assert "gone19" in result.stdout
    assert "gone20" not in result.stdout
    assert "and 5 more (--json lists all)" in result.stdout
    assert "gone00 (link to nothing)" in result.stdout
    assert "dangling_link" not in result.stdout


def test_every_reason_of_the_text_output_has_a_phrase() -> None:
    reasons = {
        *get_args(LeftOutReason),
        *get_args(KeptReason),
        *get_args(ExportRefusal),
    }

    assert set(REASON_PHRASES) == reasons


def test_an_export_and_an_import_give_the_size_of_the_copied_data(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    outside = tmp_path / "behind"
    (outside / "below").mkdir(parents=True)
    _ = (outside / "data.bin").write_bytes(b"x" * 5000)
    _ = (outside / "below" / "more.bin").write_bytes(b"x" * 2000)
    (ds.base_dir / "features" / "linked").symlink_to(outside)
    out = tmp_path / "out.mosaic"
    header = "Copied in from outside the dataset: 2 files, 7.0 KB"

    exported = invoke_ok(_export(ds, out))
    imported = invoke_ok(_import(out, tmp_path / "copy"))

    assert header in exported.stdout
    assert header in imported.stdout


def test_an_export_reads_no_size_back_from_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _dataset(tmp_path)
    outside = tmp_path / "behind"
    outside.mkdir()
    _ = (outside / "data.bin").write_bytes(b"x" * 5000)
    (ds.base_dir / "features" / "linked").symlink_to(outside)

    def refuse(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("the written file was read back")

    monkeypatch.setattr(tarfile, "open", refuse)

    result = invoke_ok(_export(ds, tmp_path / "out.mosaic"))

    assert "Copied in from outside the dataset: 1 file, 5.0 KB" in result.stdout


class _CountedName(str):
    """A member name that counts what it is compared with."""

    compared: list[str]

    def __new__(cls, name: str, compared: list[str]) -> "_CountedName":
        counted = super().__new__(cls, name)
        counted.compared = compared
        return counted

    @override
    def __eq__(self, other: object) -> bool:
        self.compared.append("==")
        return super().__eq__(other)

    __hash__ = str.__hash__

    @override
    def startswith(self, *args: object, **kwargs: object) -> bool:
        raise AssertionError("a member name was matched against every line")


def test_the_copied_in_totals_look_each_member_up_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    copied = tuple(
        CopiedIn(member=f"dataset/linked{i}", source="/s", kind=LINK_TARGET)
        for i in range(200)
    )
    compared: list[str] = []
    sizes: dict[str, int] = {
        _CountedName(f"dataset/linked{i}/deep/a", compared): 10 for i in range(200)
    }
    sizes[_CountedName("dataset/linked7", compared)] = 10
    sizes[_CountedName("dataset/other", compared)] = 10

    echo_report(Report(copied_in=copied), member_sizes=sizes)

    assert ": 201 files, 2.0 KB" in capsys.readouterr().out
    assert len(compared) <= len(sizes)


def test_a_link_to_a_name_that_is_not_utf8_is_exported(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    target = os.fsencode(tmp_path) + b"/caf\xe9"
    try:
        os.mkdir(target)
    except OSError:
        pytest.skip("this file system takes only UTF-8 names")
    with open(target + b"/a.bin", "wb") as handle:
        _ = handle.write(b"1")
    os.symlink(target, os.fsencode(ds.base_dir / "features" / "linked"))
    out = tmp_path / "out.mosaic"

    dry = invoke_ok(_export(ds, out, "--dry-run"))
    exported = invoke_ok(_export(ds, out))
    imported = invoke_ok(_import(out, tmp_path / "copy"))

    for result in (dry, exported, imported):
        assert "caf\\udce9 (through a link)" in result.stdout
    assert (tmp_path / "copy" / "features" / "linked" / "a.bin").read_bytes() == b"1"


# -- what an import says -------------------------------------------------------


def test_an_import_says_which_records_stay_in_the_file(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    out = tmp_path / "out.mosaic"
    records = {"api/annotations.json": io.BytesIO(b"x" * 5000)}
    _ = export_dataset(ds, out, records=records)

    result = invoke_ok(_import(out, tmp_path / "copy"))

    unpacked = [p for p in (tmp_path / "copy").rglob("*") if p.is_file()]
    size = format_size(sum(path.stat().st_size for path in unpacked))
    assert f": {len(unpacked)} files, {size}." in result.stdout
    assert "Records left in the project file: 1" in result.stdout
    assert "api/annotations.json" in result.stdout


def test_an_import_names_code_to_review_and_requests(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    definitions = ds.get_root("feature_definitions")
    definitions.mkdir(parents=True, exist_ok=True)
    _ = (definitions / "helper.py").write_text("VALUE = 1\n")
    weights = ds.get_root("models") / "train-pose" / "trained" / "best.pt"
    weights.parent.mkdir(parents=True)
    _ = weights.write_bytes(b"weights")
    register_trained_model(ds, "train-pose", "trained", weights)
    broken = request_path(ds.base_dir, _UNREADABLE)
    broken.parent.mkdir(parents=True, exist_ok=True)
    _ = broken.write_text('{"request_id": ')
    file = _exported(ds, tmp_path)

    result = invoke_ok(_import(file, tmp_path / "copy"))

    assert "Definitions, code to review before a run: 1" in result.stdout
    assert "helper.py" in result.stdout
    assert "Models, code to review before a run: 1" in result.stdout
    assert "train-pose trained" in result.stdout
    assert "Requests that do not read: 1" in result.stdout
    assert _UNREADABLE in result.stdout


def test_an_import_names_the_requests_that_read_as_running(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    submitted = submit_request(ds, converting_recipe(SPEED_OF_CONVERTED_STEP))
    file = _exported(ds, tmp_path)

    result = invoke_ok(_import(file, tmp_path / "copy"))

    assert "Requests that read as running: 1" in result.stdout
    assert submitted.request.request_id in result.stdout
    assert "Nothing runs in this copy" in result.stdout
    assert "can block new work here" in result.stdout
    assert "A plain 'mosaic cancel'" in result.stdout
    assert "stop the original's job" in result.stdout
    assert "Do not cancel" not in result.stdout


def _printed_cancels(stdout: str) -> list[list[str]]:
    """The arguments of each cancel command that an import printed, as a shell reads."""
    lines = [line.strip() for line in stdout.splitlines()]
    return [shlex.split(line)[1:] for line in lines if line.startswith("mosaic cancel")]


def test_the_printed_commands_cancel_the_copied_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The copy's path holds a space and a quote, and ``--out`` is relative."""
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    first = submit_request(ds, converting_recipe(SPEED_OF_CONVERTED_STEP))
    second = submit_request(
        ds, converting_recipe(SPEED_OF_CONVERTED_STEP, name="second")
    )
    # A step of another host, which a plain cancel leaves as it is.
    step = next(iter(first.request.step_executions.values()))
    _log_step(ds, step, pid=1, host="elsewhere.invalid")
    file = _exported(ds, tmp_path)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    monkeypatch.chdir(tmp_path)

    imported = invoke_ok(_import(file, Path("a copy's folder")))
    monkeypatch.chdir(tmp_path.parent)
    commands = _printed_cancels(imported.stdout)
    outcomes = [invoke_json([*command, "--json"]) for command in commands]

    ids = [first.request.request_id, second.request.request_id]
    assert sorted(command[command.index("--request") + 1] for command in commands) == (
        sorted(ids)
    )
    assert [(found["outcome"], found["status"]) for found in outcomes] == [
        ("recorded", "cancelled")
    ] * 2


def test_an_import_as_json_prints_no_command(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    submitted = submit_request(ds, converting_recipe(SPEED_OF_CONVERTED_STEP))
    file = _exported(ds, tmp_path)

    result = invoke_ok([*_import(file, tmp_path / "copy"), "--json"])

    assert "mosaic cancel" not in result.stdout
    assert submitted.request.request_id in result.stdout


# -- a process of the dataset that still runs ----------------------------------


_WAIT = "Wait for it to end, or cancel it in the dataset where it was started"


@pytest.fixture
def child() -> Iterator[subprocess.Popen[bytes]]:
    """A process of the test's own, which a job of the dataset is taken to be."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    yield process
    process.kill()
    _ = process.wait(timeout=60)


def _submitted(tmp_path: Path) -> tuple[Dataset, str, list[tuple[str, str]]]:
    """A dataset with a request, and the id and attempt of each of its steps."""
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    handle = submit_request(ds, converting_recipe(SPEED_OF_CONVERTED_STEP))
    request_id = handle.request.request_id
    request = load_request(ds.base_dir, request_id)
    return ds, request_id, list(request.step_executions.items())


def _log_step(ds: Dataset, execution_id: str, *, pid: int, host: str = "") -> None:
    """Write the run-log of a step that started as *pid* and has not ended."""
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        log.started(
            kind="feature", target="speed", host=host or socket.gethostname(), pid=pid
        )


def _step_in_run_log(
    ds: Dataset, _request_id: str, steps: list[tuple[str, str]], pid: int
) -> None:
    _log_step(ds, steps[0][1], pid=pid)


def _dead_driver_without_run_log(
    ds: Dataset, request_id: str, steps: list[tuple[str, str]], pid: int
) -> None:
    _ = write_driver_lease(
        ds.base_dir,
        request_id,
        stale=False,
        pid=exited_pid(),
        step_id=steps[0][0],
        step_pid=pid,
    )


def _live_driver_with_stale_lease(
    ds: Dataset,
    request_id: str,
    _steps: list[tuple[str, str]],
    pid: int,
    *,
    in_process: bool = False,
) -> None:
    lease = write_driver_lease(
        ds.base_dir, request_id, stale=True, pid=pid, in_process=in_process
    )
    # The driver began before the child was started, and has not refreshed since.
    stamp = datetime.datetime.now(datetime.UTC).isoformat()
    moved = lease.model_copy(update={"started_at": stamp})
    path = driver_lease_path(ds.base_dir, request_id)
    _ = path.write_text(moved.model_dump_json(), encoding="utf-8")


def _idle_in_process_driver_with_an_alive_step(
    ds: Dataset, request_id: str, steps: list[tuple[str, str]], pid: int
) -> None:
    _live_driver_with_stale_lease(ds, request_id, steps, pid, in_process=True)
    _log_step(ds, steps[0][1], pid=pid)


def _second_step_alive(
    ds: Dataset, _request_id: str, steps: list[tuple[str, str]], pid: int
) -> None:
    # The first step cannot be judged from here, and the one after it runs.
    _log_step(ds, steps[0][1], pid=pid, host="elsewhere.invalid")
    _log_step(ds, steps[1][1], pid=pid)


@pytest.mark.parametrize(
    "state",
    [
        _step_in_run_log,
        _dead_driver_without_run_log,
        _live_driver_with_stale_lease,
        _second_step_alive,
        _idle_in_process_driver_with_an_alive_step,
    ],
)
def test_a_running_process_of_a_request_refuses_the_export(
    state: Callable[[Dataset, str, list[tuple[str, str]], int], None],
    child: subprocess.Popen[bytes],
    tmp_path: Path,
) -> None:
    ds, request_id, steps = _submitted(tmp_path)
    earlier = _exported(ds, tmp_path)
    state(ds, request_id, steps, child.pid)
    out = tmp_path / "later.mosaic"

    dry = _run(_export(ds, out, "--dry-run", "--json"))
    export = _run(_export(ds, out, "--json"))
    imported = invoke_ok(_import(earlier, tmp_path / "copy"))

    refusals = _REFUSALS.validate_python(exited_with(dry, 1)["refusals"])
    assert [(r["reason"], r["paths"]) for r in refusals] == [
        ("job_running", [request_id])
    ]
    assert str(refusals[0]["message"]).endswith(_WAIT)
    payload = exited_with(export, 1)
    assert payload["reason"] == "job_running"
    assert payload["detail"] == {"paths": [request_id]}
    assert not out.exists()
    assert request_id in imported.stdout
    [command] = _printed_cancels(imported.stdout)
    assert "--record-only" in command
    assert child.poll() is None


def test_an_idle_in_process_driver_does_not_refuse_the_export(
    child: subprocess.Popen[bytes], tmp_path: Path
) -> None:
    """A notebook keeps the lease of a run that it did not finish until it ends."""
    ds, request_id, steps = _submitted(tmp_path)
    _live_driver_with_stale_lease(ds, request_id, steps, child.pid, in_process=True)

    _ = invoke_ok(_export(ds, tmp_path / "out.mosaic"))

    assert child.poll() is None


def test_a_running_cleanup_of_a_request_refuses_the_export(
    child: subprocess.Popen[bytes], tmp_path: Path
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP)
    plan = plan_with_cleanup(ds, recipe, cleanup=LOOSE)
    handle = submit_request(
        ds, recipe, cleanup=LOOSE, expect_plan=plan_fingerprint(plan)
    )
    request_id = handle.request.request_id
    cleanup = load_request(ds.base_dir, request_id).cleanup
    assert cleanup is not None
    _log_step(ds, cleanup.execution_id, pid=child.pid)

    dry = _run(_export(ds, tmp_path / "out.mosaic", "--dry-run", "--json"))

    [refusal] = _REFUSALS.validate_python(exited_with(dry, 1)["refusals"])
    assert (refusal["reason"], refusal["paths"]) == ("job_running", [request_id])
    running = f"the cleanup of request {request_id} runs on host"
    assert refusal["message"] == (
        f"{running} {socket.gethostname()} as pid {child.pid}. {_WAIT}"
    )
    assert child.poll() is None


def test_a_step_that_cannot_be_judged_does_not_refuse_the_export(
    tmp_path: Path,
) -> None:
    ds, _, steps = _submitted(tmp_path)
    _log_step(ds, steps[0][1], pid=1, host="elsewhere.invalid")

    _ = invoke_ok(_export(ds, tmp_path / "out.mosaic"))


# -- refusals ------------------------------------------------------------------


def test_the_new_refusals_have_their_kinds() -> None:
    assert (REFUSAL_KINDS["unreadable"], REFUSAL_KINDS["root_outside"]) == (
        "unavailable",
        "invalid",
    )


def test_every_refusal_reason_has_a_kind() -> None:
    reasons = {*get_args(ExportRefusal), *get_args(ImportRefusal)}

    assert set(REFUSAL_KINDS) == reasons


Named = Literal["out", "parent", "file", "elsewhere", "request", "none"]
"""What the paths of a refusal name."""


def _named(named: Named, out: Path, tmp_path: Path, file: Path = Path()) -> list[str]:
    match named:
        case "out":
            return [str(out)]
        case "parent":
            return [str(out.parent)]
        case "file":
            return [str(file)]
        case "elsewhere":
            return [str((tmp_path / "elsewhere").resolve())]
        case "request":
            return ["01REQUEST"]
        case "none":
            return []


def _existing_out(ds: Dataset, tmp_path: Path) -> Path:
    out = tmp_path / "out.mosaic"
    _ = out.write_bytes(b"mine")
    return out


def _out_inside(ds: Dataset, tmp_path: Path) -> Path:
    return ds.base_dir / "out.mosaic"


def _out_without_folder(ds: Dataset, tmp_path: Path) -> Path:
    return tmp_path / "missing" / "out.mosaic"


def _missing_file(ds: Dataset, tmp_path: Path) -> Path:
    index = ds.get_root("tracks_raw") / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(f"abs_path\n{tmp_path.resolve() / 'elsewhere'}\n")
    return tmp_path / "out.mosaic"


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs permissions that deny"
)
def test_a_file_that_does_not_read_refuses_the_export(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    held = ds.base_dir / "notes.bin"
    _ = held.write_text("x")
    held.chmod(0)
    out = tmp_path / "out.mosaic"

    dry = _run(_export(ds, out, "--dry-run"))
    export = _run(_export(ds, out, "--json"))
    held.chmod(0o644)

    assert "Cannot be read: These cannot be read" in dry.stdout
    assert "notes.bin" in dry.stdout
    payload = exited_with(export, 1)
    assert (payload["reason"], payload["kind"]) == ("unreadable", "unavailable")
    assert payload["detail"] == {"paths": ["notes.bin"]}
    assert not out.exists()


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs permissions that deny"
)
def test_a_closed_tracking_folder_refuses_the_export_as_json(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    closed = ds.base_dir / "_tracking" / "trex"
    closed.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out.mosaic"
    closed.chmod(0)

    dry = _run(_export(ds, out, "--dry-run", "--json"))
    export = _run(_export(ds, out, "--json"))
    closed.chmod(0o755)

    assert dry.exit_code == 1, dry.stderr
    assert '"unreadable"' in dry.stdout
    payload = exited_with(export, 1)
    assert payload["reason"] == "unreadable"
    assert payload["detail"] == {"paths": ["_tracking/trex"]}
    assert not out.exists()


def test_a_root_outside_refuses_the_import(tmp_path: Path) -> None:
    text = (
        f"manifest_version: {MANIFEST_VERSION}\nname: bees\nuuid: '0000'\n"
        "roots:\n  models: /elsewhere\n"
    ).encode()
    member = PlannedMember(
        name="dataset/dataset.yaml", size=len(text), source=None, content=text
    )
    header = ProjectHeader(
        dataset=DatasetIdentity(name="bees", uuid="0000"),
        mosaic_version="9.9.9",
        manifest_version=MANIFEST_VERSION,
        exported_at="2000-01-01T00:00:00+00:00",
        files=1,
        bytes=len(text),
    )
    file = tmp_path / "hand.mosaic"
    _ = write.write_archive(file, header, [member], {}, Report())

    result = _run(_import(file, tmp_path / "copy", "--json"))

    payload = exited_with(result, 1)
    assert (payload["reason"], payload["kind"]) == ("root_outside", "invalid")
    assert payload["detail"] == {"paths": ["models: /elsewhere"]}
    assert "models: /elsewhere" in result.stderr
    assert not (tmp_path / "copy").exists()


def _live_driver(ds: Dataset, tmp_path: Path) -> Path:
    _ = write_driver_lease(ds.base_dir, "01REQUEST", stale=False)
    return tmp_path / "out.mosaic"


@pytest.mark.parametrize(
    ("make", "reason", "kind", "message", "named"),
    [
        (_existing_out, "out_exists", "conflict", "exists. Choose another name", "out"),
        (
            _out_inside,
            "out_inside_dataset",
            "invalid",
            "lies inside the dataset",
            "out",
        ),
        (_out_without_folder, "no_folder", "not_found", "is not a folder", "parent"),
        (
            _missing_file,
            "missing",
            "not_found",
            "missing or cannot be read",
            "elsewhere",
        ),
        (
            _live_driver,
            "job_running",
            "conflict",
            "request 01REQUEST is driven",
            "request",
        ),
    ],
)
def test_a_refused_export_exits_with_one(
    make: Callable[[Dataset, Path], Path],
    reason: str,
    kind: str,
    message: str,
    named: Named,
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    out = make(ds, tmp_path)
    existed = out.exists()

    text = _run(_export(ds, out))
    as_json = _run(_export(ds, out, "--json"))

    assert text.exit_code == 1, text.stderr
    assert text.stdout == ""
    assert message in text.stderr
    payload = exited_with(as_json, 1)
    assert (payload["reason"], payload["kind"]) == (reason, kind)
    assert message in str(payload["message"])
    assert payload["detail"] == {"paths": _named(named, out, tmp_path)}
    assert out.exists() == existed


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (_existing_out, "out_exists"),
        (_out_inside, "out_inside_dataset"),
        (_out_without_folder, "no_folder"),
    ],
)
def test_a_dry_run_refuses_a_target_that_the_export_refuses(
    make: Callable[[Dataset, Path], Path], reason: ExportRefusal, tmp_path: Path
) -> None:
    ds = _dataset(tmp_path)
    out = make(ds, tmp_path)

    text = _run(_export(ds, out, "--dry-run"))
    as_json = _run(_export(ds, out, "--dry-run", "--json"))

    assert text.exit_code == 1, text.stderr
    assert f"  {REASON_PHRASES[reason]}: " in text.stdout
    refusals = _REFUSALS.validate_python(exited_with(as_json, 1)["refusals"])
    assert [refusal["reason"] for refusal in refusals] == [reason]


def test_a_dry_run_says_that_there_is_no_space(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _dataset(tmp_path)
    usage = shutil.disk_usage(tmp_path)

    def full(_path: Path) -> object:
        return usage._replace(free=0)

    monkeypatch.setattr(shutil, "disk_usage", full)

    result = _run(_export(ds, tmp_path / "out.mosaic", "--dry-run", "--json"))

    refusals = _REFUSALS.validate_python(exited_with(result, 1)["refusals"])
    assert [refusal["reason"] for refusal in refusals] == ["no_space"]


def test_uncommitted_rows_refuse_the_export(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = write_rows_file(ds.base_dir, "1", [key_append("features/index.csv", "a")])
    out = tmp_path / "out.mosaic"

    result = _run(_export(ds, out, "--json"))

    payload = exited_with(result, 1)
    assert (payload["reason"], payload["kind"]) == ("uncommitted_rows", "conflict")
    assert "export again" in result.stderr
    assert "reconcile" not in result.stderr
    commit = f"mosaic runs commit -m {shlex.quote(str(ds.manifest_path))}"
    assert f"{commit} --batch batch" in result.stderr
    detail = payload["detail"]
    assert isinstance(detail, dict)
    assert detail["batches"] == ["batch"]
    assert detail["paths"] == ["batch"]
    assert not out.exists()


def test_the_printed_commit_command_runs_from_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path / "my data")
    rows = [key_append(INDEX_NAME, "a")]
    # A batch of one attempt, named by it, owes no record of expected entries.
    attempt = execution_id(1)
    _ = write_attempt(ds.base_dir, attempt, attempt, rows)
    out = tmp_path / "out.mosaic"
    refused = _run(_export(ds, out))
    [command] = [
        line.strip()
        for line in refused.stderr.splitlines()
        if line.strip().startswith("mosaic runs commit")
    ]

    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    monkeypatch.chdir(tmp_path)
    _ = invoke_ok(shlex.split(command)[1:])

    _ = invoke_ok(_export(ds, out))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows takes no dataset lock")
def test_a_running_job_refuses_the_export(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    with shared_dataset_lock(ds.base_dir, purpose="run"):
        result = _run(_export(ds, tmp_path / "out.mosaic", "--json"))

    payload = exited_with(result, 1)
    assert (payload["reason"], payload["kind"]) == ("dataset_locked", "conflict")
    detail = _DETAIL.validate_python(payload["detail"])
    assert detail["paths"] == [str(ds.base_dir)]
    assert set(detail) == {"base_dir", "holders", "paths"}
    assert "lock of the dataset" in result.stderr


def test_an_index_that_does_not_read_fails_cleanly(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    index = ds.get_root("features") / "index.csv"
    _ = index.write_bytes(b'abs_path\n"unclosed\n')

    result = _run(_export(ds, tmp_path / "out.mosaic", "--dry-run"))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "the index 'features/index.csv' does not read" in result.stderr


def test_a_missing_manifest_fails(tmp_path: Path) -> None:
    out = tmp_path / "out.mosaic"

    result = _run(["export", "-m", str(tmp_path / "none.yaml"), "--out", str(out)])

    assert result.exit_code == 1
    assert "Manifest not found" in result.stderr


def _not_a_project_file(tmp_path: Path) -> tuple[Path, Path]:
    file = tmp_path / "text.mosaic"
    _ = file.write_text("not a tar")
    return file, tmp_path / "copy"


def _cut_off_file(tmp_path: Path) -> tuple[Path, Path]:
    file = _exported(_dataset(tmp_path), tmp_path)
    _ = file.write_bytes(file.read_bytes()[:3000])
    return file, tmp_path / "copy"


def _existing_folder(tmp_path: Path) -> tuple[Path, Path]:
    file = _exported(_dataset(tmp_path), tmp_path)
    (tmp_path / "copy").mkdir()
    return file, tmp_path / "copy"


def _no_parent(tmp_path: Path) -> tuple[Path, Path]:
    file = _exported(_dataset(tmp_path), tmp_path)
    return file, tmp_path / "missing" / "copy"


@pytest.mark.parametrize(
    ("make", "reason", "kind", "named"),
    [
        (_not_a_project_file, "not_a_project_file", "invalid", "file"),
        (_cut_off_file, "incomplete", "invalid", "none"),
        (_existing_folder, "out_exists", "conflict", "out"),
        (_no_parent, "no_folder", "not_found", "parent"),
    ],
)
def test_a_refused_import_exits_with_one(
    make: Callable[[Path], tuple[Path, Path]],
    reason: str,
    kind: str,
    named: Named,
    tmp_path: Path,
) -> None:
    file, out = make(tmp_path)
    existed = out.exists()

    text = _run(_import(file, out))
    as_json = _run(_import(file, out, "--json"))

    assert text.exit_code == 1, text.stderr
    assert text.stdout == ""
    payload = exited_with(as_json, 1)
    assert (payload["reason"], payload["kind"]) == (reason, kind)
    assert str(payload["message"]) in text.stderr
    assert payload["detail"] == {"paths": _named(named, out, tmp_path, file)}
    assert out.exists() == existed


def test_a_missing_file_fails(tmp_path: Path) -> None:
    result = _run(_import(tmp_path / "none.mosaic", tmp_path / "copy"))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "import failed" in result.stderr
    assert not (tmp_path / "copy").exists()


# -- signals -------------------------------------------------------------------

_STOPPING = "Stopping. Removing what was written so far"

type Handler = Callable[[int, FrameType | None], None]

_SIGNALS = [
    signal.SIGTERM,
    signal.SIGINT,
    pytest.param(
        getattr(signal, "SIGHUP", signal.SIGTERM),
        marks=pytest.mark.skipif(sys.platform == "win32", reason="no SIGHUP"),
    ),
]


@pytest.fixture
def ignored_signals() -> Iterator[Handler]:
    """A handler that does nothing, so that no signal ever ends the test run."""

    def ignore(_number: int, _frame: FrameType | None) -> None:
        return

    numbers = [signal.SIGTERM, signal.SIGINT]
    if sys.platform != "win32":
        numbers.append(signal.SIGHUP)
    previous = [(number, signal.signal(number, ignore)) for number in numbers]
    yield ignore
    for number, handler in previous:
        if handler is not None:
            _ = signal.signal(number, handler)


def _signal_at_first_read(
    monkeypatch: pytest.MonkeyPatch, output: Path, number: int
) -> list[list[Path]]:
    """Raise *number* when the writer opens its first file.

    Returns:
        The listing of *output* at each signal.
    """
    opened = write.open_source
    written: list[list[Path]] = []

    def signalled(path: Path) -> BinaryIO:
        written.append(list(output.iterdir()))
        signal.raise_signal(number)
        return opened(path)

    monkeypatch.setattr(write, "open_source", signalled)
    return written


@pytest.mark.parametrize("number", _SIGNALS)
def test_a_stopped_export_leaves_no_file(
    number: signal.Signals,
    ignored_signals: Handler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    written = _signal_at_first_read(monkeypatch, output, number)
    unlink = Path.unlink
    cleaned: list[Path] = []

    def signalled_again(path: Path, missing_ok: bool = False) -> None:
        if path.parent == output:
            cleaned.append(path)
            print("removing", file=sys.stderr)
            signal.raise_signal(number)
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", signalled_again)

    result = _run(_export(ds, output / "out.mosaic"))

    assert result.exit_code == 128 + number, result.stderr
    assert written[0], "the signal arrived before anything was written"
    assert cleaned, "no second signal arrived during the cleanup"
    assert list(output.iterdir()) == []
    assert signal.getsignal(number) is ignored_signals
    assert result.stderr.index(_STOPPING) < result.stderr.index("removing")
    assert result.stderr.count(_STOPPING) == 1


@pytest.mark.parametrize("number", _SIGNALS)
def test_a_stopped_import_leaves_no_folder(
    number: signal.Signals,
    ignored_signals: Handler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    file = _exported(_dataset(tmp_path), tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    stamp = os.utime
    written: list[list[Path]] = []

    def signalled(path: Path, *, ns: tuple[int, int]) -> None:
        stamp(path, ns=ns)
        written.append(list(output.iterdir()))
        signal.raise_signal(number)

    monkeypatch.setattr(os, "utime", signalled)
    remove = shutil.rmtree
    cleaned: list[Path] = []

    def signalled_again(path: Path, ignore_errors: bool = False) -> None:
        cleaned.append(path)
        print("removing", file=sys.stderr)
        signal.raise_signal(number)
        remove(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(shutil, "rmtree", signalled_again)

    result = _run(_import(file, output / "copy"))

    assert result.exit_code == 128 + number, result.stderr
    assert written[0], "the signal arrived before anything was written"
    assert cleaned, "no second signal arrived during the cleanup"
    assert list(output.iterdir()) == []
    assert signal.getsignal(number) is ignored_signals
    assert result.stderr.index(_STOPPING) < result.stderr.index("removing")
    assert result.stderr.count(_STOPPING) == 1


@pytest.mark.parametrize("number", _SIGNALS)
def test_an_ignored_signal_stays_ignored(
    number: signal.Signals,
    ignored_signals: Handler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = ignored_signals
    ds = _dataset(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    # What nohup leaves behind, and a script for a job in the background.
    _ = signal.signal(number, signal.SIG_IGN)
    written = _signal_at_first_read(monkeypatch, output, number)

    result = _run(_export(ds, output / "out.mosaic"))

    assert result.exit_code == 0, result.stderr
    assert written
    assert signal.getsignal(number) == signal.SIG_IGN
    assert _STOPPING not in result.stderr


class _ClosedTerminal(io.StringIO):
    @override
    def write(self, s: str, /) -> int:
        raise OSError("the terminal is gone")


def test_a_stop_is_cleaned_up_without_a_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _dataset(tmp_path)
    output = tmp_path / "output"
    output.mkdir()

    def stopped(_path: Path) -> BinaryIO:
        raise KeyboardInterrupt

    monkeypatch.setattr(write, "open_source", stopped)

    with contextlib.redirect_stderr(_ClosedTerminal()):
        with pytest.raises(KeyboardInterrupt):
            _ = export_dataset(ds, output / "out.mosaic")

    assert list(output.iterdir()) == []


def test_a_command_outside_the_main_thread_runs(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    results: list[Result] = []
    thread = threading.Thread(
        target=lambda: results.append(_run(_export(ds, tmp_path / "out.mosaic")))
    )

    thread.start()
    thread.join()

    assert results[0].exit_code == 0, results[0].stderr
