"""The agent guide's links resolve, and the guide and the help cards ship in the wheel.

``src/mosaic/agent/SKILL.md`` names documentation pages by their site URL, because
it is read in a user's project where no relative link resolves. Each URL is
checked against the page under ``docs/`` that the site builds it from.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Final

import pytest

from mosaic.agent import SITE_URL
from mosaic.core.annotations import readers
from tests.helpers import REPO_ROOT, SOURCE_ROOT, run_child

GUIDE: Final = SOURCE_ROOT / "agent" / "SKILL.md"
POSE_GUIDE: Final = REPO_ROOT / "docs" / "guides" / "tracking" / "train-a-pose-model.md"
SITE_LINK: Final = re.compile(re.escape(SITE_URL) + r"[^\s)>\]`\"']*")

BUILD_INPUTS: Final = ("src", "pyproject.toml", "README.md", "LICENSE", "NOTICE")
"""What a wheel is built from: the package source and the files pyproject names."""


def page_for(url: str) -> list[Path]:
    """The ``docs/`` files the site may build *url* from."""
    path = url.removeprefix(SITE_URL).partition("#")[0].rstrip(".,;:").strip("/")
    docs = REPO_ROOT / "docs"
    if not path:
        return [docs / "index.md"]
    return [docs / f"{path}.md", docs / path / "index.md"]


def test_every_site_url_in_the_guide_names_a_docs_page() -> None:
    urls = sorted(set(SITE_LINK.findall(GUIDE.read_text(encoding="utf-8"))))
    assert urls, f"{GUIDE} links no page of {SITE_URL}"
    missing = [url for url in urls if not any(page.is_file() for page in page_for(url))]
    assert not missing, f"{GUIDE} links pages that docs/ does not hold: {missing}"


def test_the_tracktor_bullet_states_the_frame_shift_and_links_its_section() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    start = text.index("- A Tracktor table (")
    bullet = text[start : text.index("\n- ", start + 1)]
    flat = " ".join(bullet.split())
    assert "minus 1" in flat, "the bullet omits the frame shift"
    assert "numbering" in flat and "`first_frame`" in flat, bullet
    link = SITE_URL + "guides/tracking/import/#tracktor-tables-carry-their-own-time"
    assert link in flat, f"the bullet does not link {link}"


def test_the_label_import_bullet_names_the_reader_and_links_its_section() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    start = text.index("- A DeepLabCut or Lightning Pose label file (")
    bullet = text[start : text.index("\n- ", start + 1)]
    flat = " ".join(bullet.split())
    assert "`read_deeplabcut_labels`" in flat, bullet
    link = (
        SITE_URL + "guides/tracking/train-a-pose-model/#save-annotations-as-revisions"
    )
    assert link in flat, f"the bullet does not link {link}"
    assert hasattr(readers, "read_deeplabcut_labels")


def test_the_pose_guide_shows_the_label_reader_in_its_revision_section() -> None:
    text = POSE_GUIDE.read_text(encoding="utf-8")
    section = text[text.index("### Save annotations as revisions") :]
    section = section[: section.index("\n### ", 1)]
    for needed in (
        "read_deeplabcut_labels",
        "widen",
        "image_root",
        "drop_unique_bodyparts",
        "MOSAIC_TRUST_PICKLED_FILES=1",
    ):
        assert needed in section, f"the revisions section omits {needed}"
    annotate = text[text.index("## 2. Annotate") : text.index("## 3. Train")]
    assert "read_deeplabcut_labels" in annotate
    assert "convert_lightning_pose" in annotate


def test_the_readme_train_pose_row_names_deeplabcut() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    (row,) = [
        line for line in readme.splitlines() if line.startswith("| **Train pose**")
    ]
    assert "DeepLabCut" in row


def test_the_nwb_bullet_names_the_extra_and_links_its_section() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    start = text.index("- An `nwb_pose` or `nwb_position` conversion")
    bullet = text[start : text.index("\n- ", start + 1)]
    flat = " ".join(bullet.split())
    assert 'pip install "mosaic-behavior[nwb]"' in flat, flat
    assert "`series_pattern`" in flat and "`unit`" in flat, flat
    link = SITE_URL + "guides/tracking/import/#nwb-files"
    assert link in flat, f"the bullet does not link {link}"
    page = (REPO_ROOT / "docs" / "guides" / "tracking" / "import.md").read_text(
        encoding="utf-8"
    )
    assert "\n## NWB files\n" in page, "import.md has no NWB files section"


def build_inputs() -> list[str]:
    """The tracked and unignored files a wheel is built from, relative to the root."""
    if shutil.which("git") is None:
        pytest.skip("git is not on PATH")
    completed = run_child(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        + ["--", *BUILD_INPUTS],
        cwd=REPO_ROOT,
    )
    if completed.returncode != 0:
        pytest.skip(f"not a git checkout: {completed.stderr.strip()}")
    return [name for name in completed.stdout.split("\0") if name]


def wheel_command(source: Path, dist: Path) -> list[str]:
    """A command building *source* into a wheel in *dist*, with an isolated backend.

    uv where it is on PATH, as in every CI job, and pip otherwise.
    """
    uv = shutil.which("uv")
    if uv is not None:
        return [uv, "build", "--wheel", "--out-dir", str(dist), str(source)]
    probe = run_child([sys.executable, "-m", "pip", "--version"])
    if probe.returncode != 0:
        pytest.skip("neither uv nor pip is available to build a wheel")
    return [sys.executable, "-m", "pip", "wheel", "--no-deps"] + [
        "--wheel-dir",
        str(dist),
        str(source),
    ]


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The wheel, built from a copy, which keeps the outputs out of the checkout."""
    directory = tmp_path_factory.mktemp("wheel")
    source = directory / "source"
    for name in build_inputs():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        _ = shutil.copy2(REPO_ROOT / name, target)
    dist = directory / "dist"
    completed = run_child(wheel_command(source, dist))
    assert completed.returncode == 0, completed.stderr[-2000:]
    (wheel,) = dist.glob("mosaic_behavior-*.whl")
    return wheel


@pytest.mark.slow
def test_the_wheel_ships_the_guide_the_skill_and_no_developer_guide(
    built_wheel: Path,
) -> None:
    with zipfile.ZipFile(built_wheel) as archive:
        names = archive.namelist()
    assert "mosaic/agent/SKILL.md" in names
    assert "mosaic/agent/consolidate-into-mosaic.md" in names
    developer_guides = [
        name for name in names if Path(name).name in {"CLAUDE.md", "AGENTS.md"}
    ]
    assert not developer_guides, developer_guides


@pytest.mark.slow
def test_the_unpacked_wheel_prints_a_help_card(
    built_wheel: Path, tmp_path: Path
) -> None:
    """The cards are package data, which a checkout has whatever a wheel carries."""
    cards = sorted((SOURCE_ROOT / "core" / "help_cards").glob("*.yaml"))
    assert cards
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(built_wheel) as archive:
        shipped = set(archive.namelist())
        archive.extractall(unpacked)
    missing = [
        card.name
        for card in cards
        if f"mosaic/core/help_cards/{card.name}" not in shipped
    ]
    assert not missing, f"the wheel lacks {missing}"
    environment = {**os.environ, "PYTHONPATH": str(unpacked)}

    imported = run_child(
        [sys.executable, "-c", "import mosaic; print(mosaic.__file__)"],
        cwd=tmp_path,
        env=environment,
    )
    assert imported.returncode == 0, imported.stderr[-2000:]
    assert Path(imported.stdout.strip()).is_relative_to(unpacked), imported.stdout

    printed = run_child(
        [sys.executable, "-m", "mosaic", "features", "help", "wavelet.f_max"],
        cwd=tmp_path,
        env=environment,
    )
    assert printed.returncode == 0, printed.stderr[-2000:]
    assert printed.stdout.startswith("wavelet.f_max\n"), printed.stdout
