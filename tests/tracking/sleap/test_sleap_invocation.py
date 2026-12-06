"""Unit tests for the env-aware SLEAP CLI invocation resolution.

Covers :func:`mosaic.tracking.sleap.run.sleap_invocation` (how a SLEAP console
script is launched: in a conda env, via a sibling of an explicit binary, or
beside ``sleap-convert`` on ``$PATH``) and the ``run_sleap_script`` wiring,
without invoking the real SLEAP.
"""

from __future__ import annotations

import pytest


from mosaic.tracking.sleap import run as sleap_run
from mosaic.tracking.sleap.run import (
    SLEAP_ENV,
    SleapNotFoundError,
    run_sleap_script,
    sleap_invocation,
)
from tests.helpers import FAKE_CONDA, fake_path_lookup, isolate_tool_location


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    """Unset the SLEAP variables and put fake scripts and conda on ``$PATH``.

    ``sleap-nn`` is on this fake ``$PATH`` somewhere else entirely, which a
    ``$PATH`` lookup must not answer from: SLEAP's scripts are found beside
    ``sleap-convert``, so inference and export run from one install.
    """
    isolate_tool_location(
        monkeypatch,
        SLEAP_ENV,
        found={
            "sleap-nn": "/elsewhere/sleap-nn",
            "sleap-convert": "/p/sleap-convert",
            "conda": FAKE_CONDA,
        },
    )


# --- precedence: param conda env > param bin > env conda > env bin > which ---


def test_param_conda_env_wins():
    assert sleap_invocation("sleap-nn", sleap_conda_env="sleap") == [
        "/p/bin/conda",
        "run",
        "--no-capture-output",
        "-n",
        "sleap",
        "sleap-nn",
    ]


def test_param_bin_resolves_the_named_script_as_a_sibling():
    # MOSAIC_SLEAP_BIN may point at any one console script; the requested script
    # is resolved in the same directory.
    assert sleap_invocation("sleap-nn", sleap_bin="/x/bin/sleap-convert") == [
        "/x/bin/sleap-nn"
    ]


def test_param_conda_beats_param_bin():
    got = sleap_invocation(
        "sleap-nn", sleap_conda_env="sleap", sleap_bin="/x/sleap-convert"
    )
    assert got[0] == "/p/bin/conda"


def test_env_conda(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOSAIC_SLEAP_CONDA_ENV", "envc")
    assert sleap_invocation("sleap-nn") == [
        "/p/bin/conda",
        "run",
        "--no-capture-output",
        "-n",
        "envc",
        "sleap-nn",
    ]


def test_param_beats_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOSAIC_SLEAP_CONDA_ENV", "envc")
    assert sleap_invocation("sleap-nn", sleap_bin="/x/bin/sleap-convert") == [
        "/x/bin/sleap-nn"
    ]


def test_env_bin_resolves_sibling(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOSAIC_SLEAP_BIN", "/y/bin/sleap-convert")
    assert sleap_invocation("sleap-nn") == ["/y/bin/sleap-nn"]


def test_default_path_lookup_runs_every_script_beside_sleap_convert():
    assert sleap_invocation("sleap-nn") == ["/p/sleap-nn"]
    assert sleap_invocation("sleap-convert") == ["/p/sleap-convert"]
    assert sleap_invocation("python") == ["/p/python"]


# --- error paths ---


def test_default_missing_raises(monkeypatch: pytest.MonkeyPatch):
    fake_path_lookup(monkeypatch, {})
    with pytest.raises(SleapNotFoundError):
        sleap_invocation("sleap-nn")


def test_sleap_nn_alone_on_path_is_not_a_sleap_install(
    monkeypatch: pytest.MonkeyPatch,
):
    """``$PATH`` finds the environment through ``sleap-convert``, which sleap-nn lacks.

    A bare ``pip install sleap-nn`` exports, and is named by
    ``MOSAIC_SLEAP_CONDA_ENV`` or ``MOSAIC_SLEAP_BIN``.
    """
    fake_path_lookup(monkeypatch, {"sleap-nn": "/elsewhere/sleap-nn"})
    with pytest.raises(SleapNotFoundError):
        sleap_invocation("sleap-nn")


def test_conda_missing_raises(monkeypatch: pytest.MonkeyPatch):
    fake_path_lookup(monkeypatch, {})
    with pytest.raises(SleapNotFoundError):
        sleap_invocation("sleap-nn", sleap_conda_env="sleap")


def test_conda_uses_conda_exe_fallback(monkeypatch: pytest.MonkeyPatch):
    fake_path_lookup(monkeypatch, {})
    monkeypatch.setenv("CONDA_EXE", "/opt/conda/bin/conda")
    assert sleap_invocation("sleap-nn", sleap_conda_env="sleap")[0] == (
        "/opt/conda/bin/conda"
    )


# --- run_sleap_script wires invocation + args into the supervised call ---


def test_run_sleap_script_threads_invocation_and_neutralizes_mpl(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}

    def fake_supervised(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env")
        return ("ok", "", 0)  # (stdout, stderr, returncode)

    monkeypatch.setattr(sleap_run, "run_supervised", fake_supervised)
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")

    out, err = run_sleap_script(
        ["/p/bin/conda", "run", "-n", "sleap", "sleap-nn"],
        ["video.mp4", "-o", "out.slp"],
        idle_timeout=5,
    )
    assert captured["cmd"][:5] == ["/p/bin/conda", "run", "-n", "sleap", "sleap-nn"]
    assert captured["cmd"][-3:] == ["video.mp4", "-o", "out.slp"]
    # an inherited Jupyter module:// backend is neutralised for the subprocess
    assert captured["env"]["MPLBACKEND"] == "Agg"
    assert out == "ok"
