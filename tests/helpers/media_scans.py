"""Scanning the media sources of a dataset and reading what the scan reports."""

from __future__ import annotations

from collections.abc import Sequence

from mosaic.core.dataset import Dataset
from mosaic.core.scan_findings import ScanFinding, ScanProblem
from tests.helpers.motif_stores import media_index_bytes

__all__ = ["finding_of", "problems", "scan", "scan_changing_nothing"]


def scan(
    dataset: Dataset,
    *,
    reassign: bool = False,
    only: Sequence[str] = (),
    prune: bool = False,
) -> tuple[ScanFinding, ...]:
    """Scan the media sources and return what the scan reports."""
    return dataset.scan_media(
        reassign=reassign, only=only, prune_unsourced=prune
    ).findings


def scan_changing_nothing(
    dataset: Dataset, *, reassign: bool = False
) -> tuple[ScanFinding, ...]:
    """Scan, check that no index byte changed, and return the findings."""
    before = media_index_bytes(dataset)
    found = scan(dataset, reassign=reassign)
    assert media_index_bytes(dataset) == before
    return found


def problems(findings: Sequence[ScanFinding]) -> list[ScanProblem]:
    """The problem of each finding, sorted."""
    return sorted(finding.problem for finding in findings)


def finding_of(findings: Sequence[ScanFinding], problem: ScanProblem) -> ScanFinding:
    """The one finding of *problem*."""
    (finding,) = [found for found in findings if found.problem == problem]
    return finding
