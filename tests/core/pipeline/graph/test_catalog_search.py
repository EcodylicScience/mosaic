"""Step types of the catalog index ranked against a query by ``search_catalog``.

The hand-built rows isolate one ranking rule each. The last tests search the
registered catalog.
"""

from __future__ import annotations

import json

import pytest

from mosaic.core.pipeline.graph import (
    CatalogIndexEntry,
    catalog_index,
    catalog_listing,
    filter_catalog,
    search_catalog,
    unmatched_words,
)


def _entry(
    name: str,
    summary: str = "",
    category: str = "per-frame",
    keywords: tuple[str, ...] = (),
) -> CatalogIndexEntry:
    """An index row that differs from the others by its name, summary and words."""
    return CatalogIndexEntry(
        name=name,
        type="feature",
        version="0.1",
        category=category,
        summary=summary,
        lane="feature-compute",
        emits="individual",
        requires=None,
        provides=None,
        passthrough=False,
        payload_families=False,
        unavailable=None,
        license_note=None,
        keywords=keywords,
    )


def _names(entries: list[CatalogIndexEntry], query: str) -> list[str]:
    return [match.entry.name for match in search_catalog(entries, query)]


def test_each_tier_ranks_above_the_next() -> None:
    """The name, its words begun, the name's text, part of it, then summary only."""
    ranked = [
        _entry("speed-angvel"),
        _entry("angvel-speedup"),
        _entry("airspeed-angvel"),
        _entry("speed-filter", summary="Smooths angvel."),
        _entry("smoother", summary="Smooths speed and angvel."),
    ]

    assert _names(ranked[::-1], "speed angvel") == [entry.name for entry in ranked]


def test_a_word_that_occurs_nowhere_leaves_the_entry_out_of_a_full_match() -> None:
    entries = [
        _entry("speed-angvel", summary="Speed and angular velocity."),
        _entry("heading-speed"),
        _entry("heading"),
    ]

    assert _names(entries, "speed angvel") == ["speed-angvel"]
    assert _names(entries, "angular") == ["speed-angvel"]


def test_a_query_no_entry_matches_whole_returns_the_entries_matching_some_words() -> (
    None
):
    entries = [
        _entry("speed-angvel", summary="Speed and angular velocity."),
        _entry("heading"),
        _entry("body-scale"),
    ]

    assert _names(entries, "speed heading") == ["heading", "speed-angvel"]
    assert _names(entries, "scale zzzxqv") == ["body-scale"]
    assert _names(entries, "zzzxqv") == []


def test_a_partial_match_ranks_by_how_many_words_it_matches() -> None:
    entries = [
        _entry("alpha-one"),
        _entry("alpha-beta-two"),
        _entry("beta", summary="Mentions gamma."),
        _entry("delta-gamma"),
    ]

    assert _names(entries, "alpha beta gamma epsilon") == [
        "alpha-beta-two",
        "beta",
        "alpha-one",
        "delta-gamma",
    ]


def test_a_partial_match_is_ranked_by_the_tiers_over_the_words_it_matches() -> None:
    entries = [
        _entry("smoother", summary="Smooths speed."),
        _entry("speed-filter"),
        _entry("airspeed"),
    ]

    assert _names(entries, "speed zzzxqv") == ["speed-filter", "airspeed", "smoother"]


def test_a_partial_match_key_sorts_after_a_full_match_key_of_the_same_shape() -> None:
    entries = [_entry("speed-angvel"), _entry("speed"), _entry("angvel")]

    whole = search_catalog(entries, "speed angvel")
    partial = search_catalog(entries, "speed angvel heading")

    assert [match.entry.name for match in whole] == ["speed-angvel"]
    assert [match.entry.name for match in partial] == [
        "speed-angvel",
        "speed",
        "angvel",
    ]
    assert {len(match.key) for match in whole} == {len(match.key) for match in partial}
    assert whole[0].key < partial[0].key


def test_unmatched_words_are_the_words_no_entry_contains() -> None:
    entries = [_entry("speed-angvel", summary="Angular velocity."), _entry("heading")]

    assert unmatched_words(entries, "speed follow heading chase") == ("follow", "chase")
    assert unmatched_words(entries, "Speed_Angvel") == ()
    assert unmatched_words(entries, "") == ()
    assert unmatched_words(entries, "zzzxqv zzzxqv") == ("zzzxqv",)


def test_a_filter_keeps_the_entries_that_satisfy_every_filter_given() -> None:
    world = _entry("pair-world").model_copy(update={"track_spaces": ("world_m",)})
    plane = _entry("heading", category="pose").model_copy(
        update={"track_spaces": ("image_px", "plane_cm")}
    )
    op = _entry("convert-tracks").model_copy(update={"type": "op"})
    missing = _entry("needs-gpu").model_copy(
        update={"unavailable": "no GPU", "track_spaces": ("world_m",)}
    )
    entries = [world, plane, op, missing]

    def names(found: list[CatalogIndexEntry]) -> list[str]:
        return [entry.name for entry in found]

    assert names(filter_catalog(entries)) == [
        "pair-world",
        "heading",
        "convert-tracks",
        "needs-gpu",
    ]
    assert names(filter_catalog(entries, type="op")) == ["convert-tracks"]
    assert names(filter_catalog(entries, category="pose")) == ["heading"]
    assert names(filter_catalog(entries, track_space="world_m")) == [
        "pair-world",
        "convert-tracks",
        "needs-gpu",
    ]
    assert names(filter_catalog(entries, available_only=True)) == [
        "pair-world",
        "heading",
        "convert-tracks",
    ]
    assert names(
        filter_catalog(entries, track_space="world_m", available_only=True)
    ) == ["pair-world", "convert-tracks"]


def test_more_words_equal_to_name_words_rank_first_within_a_tier() -> None:
    entries = [_entry("speedy-angvel"), _entry("speed-angvel-extra")]

    assert _names(entries, "speed angvel") == ["speed-angvel-extra", "speedy-angvel"]


def test_a_word_in_the_summary_ranks_above_one_in_the_category_only() -> None:
    entries = [
        _entry("aa", category="per-frame"),
        _entry("zz-longer", summary="One value per frame.", category="summary"),
    ]

    assert _names(entries, "frame") == ["zz-longer", "aa"]


def test_a_word_equal_to_the_singular_of_a_name_word_counts_as_equal() -> None:
    entries = [_entry("track-subsample"), _entry("tracks"), _entry("trackers")]

    assert _names(entries, "track") == ["tracks", "track-subsample", "trackers"]


def test_ties_go_to_the_shorter_name_then_the_name() -> None:
    entries = [_entry("speed-long"), _entry("speed-b"), _entry("speed-a")]

    assert _names(entries, "speed") == ["speed-a", "speed-b", "speed-long"]


def test_a_word_found_only_in_the_keywords_matches_as_a_summary_word() -> None:
    entries = [_entry("pairwise", keywords=("social force",)), _entry("heading")]

    ranked = search_catalog(entries, "force")

    assert [match.entry.name for match in ranked] == ["pairwise"]
    assert ranked[0].key[0] == "000004"


def test_a_name_word_and_a_keyword_word_match_at_tier_three() -> None:
    entries = [_entry("nn-delta-bins", keywords=("social force",))]

    ranked = search_catalog(entries, "delta force")

    assert [match.key[0] for match in ranked] == ["000003"]


def test_a_keyword_never_outranks_a_name_match() -> None:
    entries = [
        _entry("annotator", keywords=("force map",)),
        _entry("force-map"),
        _entry("force-field", summary="A map of forces."),
    ]

    assert _names(entries, "force map") == [
        "force-map",
        "force-field",
        "annotator",
    ]


def test_a_keyword_listed_in_a_name_only_query_changes_nothing() -> None:
    plain = [_entry("speed-angvel"), _entry("speed-b")]
    keyed = [_entry("speed-angvel", keywords=("velocity",)), _entry("speed-b")]

    assert _names(plain, "speed") == _names(keyed, "speed")


@pytest.mark.parametrize(
    "query", ["speed_angvel", "speed angvel", "Speed-Angvel", "  SPEED -- angvel "]
)
def test_case_spaces_hyphens_and_underscores_are_alike(query: str) -> None:
    entries = [_entry("angvel-speed"), _entry("speed-angvel"), _entry("speed")]

    ranked = search_catalog(entries, query)

    assert [match.entry.name for match in ranked] == ["speed-angvel", "angvel-speed"]
    assert ranked[0].key[0] == "000000"
    assert ranked[1].key[0] == "000001"


@pytest.mark.parametrize("query", ["", "   ", "-_"])
def test_a_query_without_words_lists_every_entry_by_name(query: str) -> None:
    entries = [_entry("speed-angvel"), _entry("heading"), _entry("body-scale")]

    ranked = search_catalog(entries, query)

    assert [match.entry.name for match in ranked] == [
        "body-scale",
        "heading",
        "speed-angvel",
    ]
    assert [match.key[-1] for match in ranked] == [
        "body-scale",
        "heading",
        "speed-angvel",
    ]
    assert {len(match.key) for match in ranked} == {
        len(search_catalog(entries, "speed")[0].key)
    }


def test_the_ranking_does_not_depend_on_the_input_order() -> None:
    entries = [
        _entry("speed-angvel"),
        _entry("nn-delta-bins", summary="Bin dangle and dspeed."),
        _entry("speed-b"),
        _entry("speed-a"),
        _entry("airspeed"),
    ]

    forward = search_catalog(entries, "speed")
    backward = search_catalog(entries[::-1], "speed")

    assert forward == backward
    assert len({match.key for match in forward}) == len(forward)
    assert [match.key for match in forward] == sorted(match.key for match in forward)


@pytest.mark.parametrize(
    ("query", "first"),
    [
        ("speed", "speed-angvel"),
        ("angvel", "speed-angvel"),
        ("kmeans", "global-kmeans"),
        ("track", "tracks"),
        ("egocentric crop", "egocentric-crop"),
        ("egocentric_crop", "egocentric-crop"),
    ],
)
def test_the_registered_catalog_ranks_the_named_step_first(
    query: str, first: str
) -> None:
    ranked = _names(list(catalog_index().entries), query)

    assert ranked[0] == first


@pytest.mark.parametrize(
    "query", ["social force", "social force map", "force map", "Force_Map"]
)
def test_the_registered_catalog_finds_the_social_force_features(query: str) -> None:
    found = set(_names(list(catalog_index().entries), query))

    assert {"nn-delta-response", "nn-delta-bins", "neighbor-delta-response"} <= found


@pytest.mark.parametrize(
    ("query", "step_type"),
    [
        ("distance to wall", "roi-occupancy"),
        ("thigmotaxis", "roi-occupancy"),
        ("group area", "collective-motion-metrics"),
        ("convex hull", "collective-motion-metrics"),
        ("alpha shape", "collective-motion-metrics"),
    ],
)
def test_the_registered_catalog_finds_a_step_type_by_a_measure_it_computes(
    query: str, step_type: str
) -> None:
    entries = list(catalog_index().entries)

    assert step_type in _names(entries, query)
    assert unmatched_words(entries, query) == ()


def test_the_registered_catalog_finds_the_steps_a_query_of_several_things_names() -> (
    None
):
    entries = list(catalog_index().entries)
    query = "cluster kmeans state model hmm embedding"

    assert {"arhmm", "global-kmeans"} <= set(_names(entries, query))
    assert unmatched_words(entries, query) == ()


def test_the_registered_catalog_lists_the_pair_steps_for_a_query_two_words_miss() -> (
    None
):
    entries = list(catalog_index().entries)
    query = "follow chase pair"

    names = _names(entries, query)

    assert unmatched_words(entries, query) == ("follow", "chase")
    assert all(name.startswith("pair-") for name in names[:3])
    assert {"pair-facing", "pair-position"} <= set(names)


def test_a_listing_groups_names_by_category_and_keeps_summaries_that_fit() -> None:
    entries = [
        _entry("speed", summary="Speed per frame.", category="per-frame"),
        _entry("kmeans", summary="Clusters templates.", category="global"),
        _entry("heading", summary="Heading per frame.", category="per-frame"),
        _entry("tracks", summary="The tracks.", category=""),
    ]

    listed = catalog_listing(entries, budget=1000)

    assert listed == {
        "per-frame": {"speed": "Speed per frame.", "heading": "Heading per frame."},
        "global": {"kmeans": "Clusters templates."},
        "": {"tracks": "The tracks."},
    }


def test_a_listing_over_its_budget_shortens_every_summary_at_a_word() -> None:
    long = "Per-frame body heading derived from pose keypoints and smoothed."
    entries = [_entry(f"step-{index}", summary=long) for index in range(10)]

    listed = catalog_listing(entries, budget=600)
    summaries = set(listed["per-frame"].values())

    assert len(json.dumps(listed, separators=(",", ":"))) <= 600
    assert len(summaries) == 1
    (summary,) = summaries
    assert summary.endswith("...")
    assert long.startswith(summary.removesuffix("..."))
    assert long[len(summary) - 3] == " "


def test_a_listing_too_long_for_any_summary_lists_names_alone() -> None:
    entries = [_entry(f"step-{index}", summary="Some words.") for index in range(10)]

    listed = catalog_listing(entries, budget=50)

    assert listed == {"per-frame": {entry.name: "" for entry in entries}}
