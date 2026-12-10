"""The generated features reference states the restriction a feature's license carries.

A feature whose prerequisite is a `RestrictedUse` lists the license note in the
catalog. The reference renders a feature's docstring summary alone, so the license
note of a restricted feature is rendered under its heading from the catalog.
"""

from __future__ import annotations

import importlib.util
import re
from types import ModuleType

import pytest

from tests.helpers import REPO_ROOT

GENERATOR = REPO_ROOT / "scripts" / "gen_docs_reference.py"
FEATURES_PAGE = REPO_ROOT / "docs" / "reference" / "features.md"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_docs_reference", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _section(page: str, slug: str) -> str:
    """The text under the `### slug` heading, up to the next feature heading."""
    pattern = rf"^### `{re.escape(slug)}`\n(.*?)(?=^### |^## |\Z)"
    match = re.search(pattern, page, re.S | re.M)
    assert match is not None, f"{slug} has no heading"
    return match.group(1)


def _restricted_features() -> dict[str, str]:
    notes: dict[str, str] = _load_generator().feature_license_notes()
    return notes


def test_kpms_is_among_the_restricted_features() -> None:
    assert "kpms" in _restricted_features()


@pytest.mark.parametrize("source", ["rendered", "committed"])
def test_each_restricted_feature_shows_its_license_note_under_its_heading(
    source: str,
) -> None:
    """The rendered page and the committed page both carry the note."""
    page = (
        _load_generator().render_features()
        if source == "rendered"
        else FEATURES_PAGE.read_text(encoding="utf-8")
    )
    for slug, note in _restricted_features().items():
        section = _section(page, slug)
        assert '!!! warning "License restriction"' in section, slug
        assert note in " ".join(section.split()), slug
