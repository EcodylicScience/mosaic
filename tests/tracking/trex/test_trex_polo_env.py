"""Which TREx environment a detection model runs in.

A POLO point model pickles a class that upstream Ultralytics does not define, so
TREx loads it only from an environment that holds the POLO fork. A ``train-points``
run id names such a model, and a bare weights file is read for the class. The
choice is placement: it never reaches a run id.
"""

from __future__ import annotations

import pickle
import sys
import types
import zipfile
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline.toolenv import tool_invocation
from mosaic.tracking import run_trex
from mosaic.tracking.trex.model_env import (
    checkpoint_holds_polo_model,
    trex_env_for_detect_model,
)
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.run import TREX_ENV, TREX_POLO_ENV
from tests.helpers import (
    FAKE_CONDA,
    FakeTrex,
    install_fake_trex,
    isolate_tool_location,
    register_trained_model,
    scope_over,
    stub_media_dataset,
)

POLO_RUN = "train-points.1-deadbeef01"
POSE_RUN = "train-pose.1-deadbeef02"


@pytest.fixture(autouse=True)
def _isolated_tool_location(monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_tool_location(
        monkeypatch,
        TREX_ENV,
        TREX_POLO_ENV,
        found={"trex": "/p/trex", "conda": FAKE_CONDA},
    )


def _checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    class_name: str,
    *,
    protocol: int,
    name_first: bool = False,
) -> Path:
    """Write a zip checkpoint whose pickle references ``ultralytics.nn.tasks.<class_name>``.

    With ``name_first`` the pickle holds the class's name as a string before the
    class is referenced, so a protocol 4 pickle fetches that name from its memo.

    The modules exist only while the pickle is made, so the file is read by a
    process that has no Ultralytics, as the test of the check requires.
    """
    with monkeypatch.context() as patch:
        for name in ("ultralytics", "ultralytics.nn", "ultralytics.nn.tasks"):
            patch.setitem(sys.modules, name, types.ModuleType(name))
        module = sys.modules["ultralytics.nn.tasks"]
        cls = type(class_name, (), {"__module__": module.__name__})
        setattr(module, class_name, cls)
        saved = {"model": cls(), "epoch": 3}
        if name_first:
            saved = {"name": cls.__qualname__, **saved}
        payload = pickle.dumps(saved, protocol=protocol)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("best/data.pkl", payload)
        archive.writestr("best/data/0", b"\0" * 64)
    return path


@pytest.mark.parametrize("protocol", [2, 4])
def test_a_checkpoint_pickling_the_localization_model_needs_the_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: int
) -> None:
    weights = _checkpoint(
        monkeypatch, tmp_path / "polo.pt", "LocalizationModel", protocol=protocol
    )

    assert checkpoint_holds_polo_model(weights)


def test_a_class_name_fetched_from_the_memo_is_still_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = _checkpoint(
        monkeypatch,
        tmp_path / "polo.pt",
        "LocalizationModel",
        protocol=4,
        name_first=True,
    )

    assert checkpoint_holds_polo_model(weights)


@pytest.mark.parametrize("protocol", [2, 4])
def test_a_checkpoint_of_an_upstream_model_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: int
) -> None:
    weights = _checkpoint(
        monkeypatch, tmp_path / "pose.pt", "PoseModel", protocol=protocol
    )

    assert not checkpoint_holds_polo_model(weights)


def test_the_check_never_unpickles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = _checkpoint(
        monkeypatch, tmp_path / "polo.pt", "LocalizationModel", protocol=2
    )

    # `ultralytics` is not importable here, so an unpickle would raise.
    assert "ultralytics.nn.tasks" not in sys.modules
    assert checkpoint_holds_polo_model(weights)


@pytest.mark.parametrize("content", [b"", b"not a zip", b"PK\x03\x04truncated"])
def test_a_file_that_is_not_a_checkpoint_does_not(
    tmp_path: Path, content: bytes
) -> None:
    weights = tmp_path / "w.pt"
    _ = weights.write_bytes(content)

    assert not checkpoint_holds_polo_model(weights)


def test_a_zip_without_a_pickle_does_not(tmp_path: Path) -> None:
    weights = tmp_path / "w.pt"
    with zipfile.ZipFile(weights, "w") as archive:
        archive.writestr("readme.txt", "LocalizationModel")

    assert not checkpoint_holds_polo_model(weights)


def test_a_missing_path_and_a_directory_do_not(tmp_path: Path) -> None:
    assert not checkpoint_holds_polo_model(tmp_path / "absent.pt")
    assert not checkpoint_holds_polo_model(tmp_path)


def test_without_a_detection_model_the_main_environment_runs() -> None:
    assert trex_env_for_detect_model(None, None) is TREX_ENV


def test_a_points_run_runs_in_the_polo_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")

    assert trex_env_for_detect_model(POLO_RUN, Path("best.pt")) is TREX_POLO_ENV


def test_a_pose_run_runs_in_the_main_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")

    assert trex_env_for_detect_model(POSE_RUN, Path("best.pt")) is TREX_ENV


def test_a_run_id_is_not_read_for_the_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kind of a run id decides, so the weights file is never opened."""
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")

    assert trex_env_for_detect_model(POLO_RUN, tmp_path / "absent.pt") is TREX_POLO_ENV


def test_a_bare_path_holding_the_fork_class_runs_in_the_polo_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")
    weights = _checkpoint(
        monkeypatch, tmp_path / "polo.pt", "LocalizationModel", protocol=2
    )

    assert trex_env_for_detect_model(str(weights), weights) is TREX_POLO_ENV


def test_a_bare_path_without_the_class_stays_in_the_main_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")
    weights = _checkpoint(monkeypatch, tmp_path / "pose.pt", "PoseModel", protocol=2)

    assert trex_env_for_detect_model(str(weights), weights) is TREX_ENV


def test_a_polo_model_without_a_polo_environment_falls_back_to_the_main_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = _checkpoint(
        monkeypatch, tmp_path / "polo.pt", "LocalizationModel", protocol=2
    )

    assert trex_env_for_detect_model(POLO_RUN, weights) is TREX_ENV
    assert trex_env_for_detect_model(str(weights), weights) is TREX_ENV


def test_the_polo_binary_variable_alone_selects_the_polo_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_BIN", "/opt/polo/bin/trex")

    assert trex_env_for_detect_model(POLO_RUN, Path("best.pt")) is TREX_POLO_ENV


def test_the_polo_environment_is_launched_through_its_own_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_CONDA_ENV", "trex")
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")

    assert tool_invocation(TREX_ENV, executable="trex")[-2:] == ["trex", "trex"]
    assert tool_invocation(TREX_POLO_ENV, executable="trex")[-2:] == [
        "trex-polo",
        "trex",
    ]


def test_the_polo_environment_takes_the_display_of_the_main_one() -> None:
    assert TREX_POLO_ENV.display_var == TREX_ENV.display_var == "MOSAIC_TREX_DISPLAY"


def _register(ds: Dataset, kind: str, run_id: str) -> Path:
    weights = model_run_root(ds, kind, run_id) / "train" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    _ = weights.write_bytes(b"pt")
    register_trained_model(ds, kind, run_id, weights)
    return weights


def test_run_trex_launches_both_phases_in_the_environment_of_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")
    ds = stub_media_dataset(tmp_path, ["vid1"])
    _ = _register(ds, "train-points", POLO_RUN)
    _ = _register(ds, "train-pose", POSE_RUN)

    polo = install_fake_trex(monkeypatch, FakeTrex())
    _ = run_trex(
        ds,
        TrexParams(detect_model=POLO_RUN, detect_type="yolo"),
        scope_over(("", "vid1")),
    )
    assert [kwargs["env"] for kwargs in polo.convert_kwargs] == [TREX_POLO_ENV]
    assert [kwargs["env"] for kwargs in polo.track_kwargs] == [TREX_POLO_ENV]

    pose = install_fake_trex(monkeypatch, FakeTrex())
    _ = run_trex(
        ds,
        TrexParams(detect_model=POSE_RUN, detect_type="yolo"),
        scope_over(("", "vid1")),
    )
    assert [kwargs["env"] for kwargs in pose.convert_kwargs] == [TREX_ENV]
    assert [kwargs["env"] for kwargs in pose.track_kwargs] == [TREX_ENV]


def test_a_run_without_a_detection_model_runs_in_the_main_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")
    ds = stub_media_dataset(tmp_path, ["vid1"])

    fake = install_fake_trex(monkeypatch, FakeTrex())
    _ = run_trex(
        ds, TrexParams(detect_type="background_subtraction"), scope_over(("", "vid1"))
    )

    assert [kwargs["env"] for kwargs in fake.convert_kwargs] == [TREX_ENV]


def test_the_environment_never_reaches_the_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path, ["vid1"])
    _ = _register(ds, "train-points", POLO_RUN)
    params = TrexParams(detect_model=POLO_RUN, detect_type="yolo")
    scope = scope_over(("", "vid1"))

    _ = install_fake_trex(monkeypatch, FakeTrex())
    main_only = run_trex(ds, params, scope)
    monkeypatch.setenv("MOSAIC_TREX_POLO_CONDA_ENV", "trex-polo")
    _ = install_fake_trex(monkeypatch, FakeTrex())
    with_polo = run_trex(ds, params, scope, overwrite=True)
    monkeypatch.setenv("MOSAIC_TREX_CONDA_ENV", "elsewhere")
    monkeypatch.setenv("MOSAIC_TREX_POLO_BIN", "/x/trex")
    _ = install_fake_trex(monkeypatch, FakeTrex())
    elsewhere = run_trex(ds, params, scope, overwrite=True)

    assert main_only == with_polo == elsewhere
