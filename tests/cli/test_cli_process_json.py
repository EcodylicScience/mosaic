"""``--json`` of a run in process mode is the whole of standard output.

A process worker converts a tracks row or a raw file, and what its converter prints
must not reach the standard output that holds the JSON.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from tests.helpers import (
    as_source_rows,
    converted_read_dataset,
    install_read_converters,
    registered_read_converters,
    run_child,
)

SEQUENCES = ["s1", "s2"]

COMMANDS = {
    "run": (["run", "--feature", "speed-angvel"], True),
    "convert-tracks": (
        ["convert-tracks", "--source-format", "read__printing", "--overwrite"],
        False,
    ),
}
"""Each command, and whether it reads ``source`` rows."""


@pytest.mark.parametrize("name", COMMANDS)
def test_what_a_worker_prints_is_not_mixed_into_the_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    command, over_source_rows = COMMANDS[name]
    install_read_converters(monkeypatch, tmp_path / "installed")
    with registered_read_converters():
        ds = converted_read_dataset(
            tmp_path / "ds", SEQUENCES, src_format="read__printing"
        )
        if over_source_rows:
            as_source_rows(ds)

    completed = run_child(
        [
            sys.executable,
            "-m",
            "mosaic",
            *command,
            "--manifest",
            str(ds.manifest_path),
            "--workers",
            "2",
            "--parallel-mode",
            "process",
            "--json",
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )

    assert completed.returncode == 0, completed.stderr
    _ = json.loads(completed.stdout)
    for sequence in SEQUENCES:
        assert f"reading {sequence}.rt" in completed.stderr
