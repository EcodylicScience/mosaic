"""What a recipe is refused for, decided against the real registries.

The semantic half of recipe validation, which needs ``FEATURES`` and ``OPS`` and
so lives apart from ``test_pipeline_recipe.py``'s structural half. Every case
here is one a graph would otherwise discover at run time -- after the expensive
steps above it had already run -- or would not discover at all, the sharpest
being a multi-input join of mismatched entity granularity, which produces a
per-frame cartesian product and raises nothing.

No dataset is built anywhere in this file, and that is the property being
measured as much as any single refusal: a canvas asks these questions with
nothing selected.
"""

from __future__ import annotations

from typing import NoReturn

import pytest

from mosaic.core.pipeline.graph import (
    Problem,
    Recipe,
    RecipeInvalid,
    check_recipe,
    read_recipe,
    reject_unless_valid,
    resolved_columns,
    validation_report,
)
from mosaic.core.pipeline.graph import validate as validate_module
from mosaic.core.pipeline.series_context import series_overlap_refusal
from tests.helpers import CONVERT_LABELS_STEP, KEEP_AND_DROP, joined_summaries

type Document = dict[str, object]


def _problems(document: Document) -> tuple[Problem, ...]:
    """Every fault in *document*, which must parse as a recipe first."""
    return check_recipe(Recipe.model_validate(document))


def _at(document: Document, where: str) -> Problem:
    """The one problem reported at *where*, or a failure naming what was found."""
    found = [problem for problem in _problems(document) if problem.where == where]
    assert len(found) == 1, (
        f"expected one problem at {where}, got {_problems(document)}"
    )
    return found[0]


# A chain that validates, for the cases that need a well-formed neighbour.
SPEED_STEP: Document = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}

WORKED_EXAMPLE: Document = {
    "schema_version": 1,
    "name": "trex to global tsne",
    "steps": [
        {
            "id": "transcode",
            "type": "op",
            "kind": "transcode",
            "params": {"target": "analysis"},
        },
        {
            "id": "trex",
            "type": "op",
            "kind": "trex",
            "params": {
                "detect_type": "background_subtraction",
                "track_max_individuals": 4,
                "cm_per_pixel": 0.05,
            },
            "after": ["transcode"],
        },
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "trex"},
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 8},
        },
        {
            "id": "tsne",
            "type": "feature",
            "feature": "global-tsne",
            "inputs": [{"step": "speed"}],
            "params": {
                "templates": {"step": "templates", "pattern": "templates.parquet"},
                "perplexity": 5,
            },
        },
    ],
}


def test_the_worked_example_validates() -> None:
    """The five-step graph the phase is written around must be admissible.

    Its transcode step names no entries, deliberately: an op step's scope comes
    from the plan, because a recipe naming ``(group, sequence)`` pairs is about
    one dataset and a recipe is meant to travel.
    """
    reject_unless_valid(Recipe.model_validate(WORKED_EXAMPLE))


def test_an_unknown_feature_slug_is_refused_by_name() -> None:
    problem = _at(
        {"steps": [{"id": "a", "type": "feature", "feature": "no-such-feature"}]},
        "feature",
    )
    assert "no-such-feature" in problem.message


def test_an_unknown_op_kind_is_refused_by_name() -> None:
    problem = _at({"steps": [{"id": "a", "type": "op", "kind": "no-such-op"}]}, "kind")
    assert "no-such-op" in problem.message


def test_params_are_validated_against_the_feature_s_own_model() -> None:
    """Not against a schema copy: the model is what the run will validate with."""
    problem = _at(
        {
            "steps": [
                {
                    "id": "a",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "params": {"not_a_field": 1},
                }
            ]
        },
        "params.not_a_field",
    )
    assert "not permitted" in problem.message


def test_a_cycle_is_reported_once_and_stops_the_walk() -> None:
    """Every other question is asked of a step's upstreams, and a cycle has none."""
    problems = _problems(
        {
            "steps": [
                {
                    "id": "a",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": [{"step": "b"}],
                },
                {
                    "id": "b",
                    "type": "feature",
                    "feature": "temporal-stack",
                    "inputs": [{"step": "a"}],
                },
            ]
        }
    )
    assert len(problems) == 1
    assert "cycle" in problems[0].message
    assert problems[0].step == ""


def test_a_reference_in_a_field_that_holds_a_plain_value_is_refused() -> None:
    """A reference substituted into a number is a type error two layers down."""
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "tsne",
                    "type": "feature",
                    "feature": "global-tsne",
                    "inputs": [{"step": "speed"}],
                    "params": {"perplexity": {"step": "speed"}},
                },
            ]
        },
        "params.perplexity",
    )
    assert "run reference" in problem.message


def test_a_reference_in_a_field_the_model_does_not_declare_is_refused() -> None:
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "nn",
                    "type": "feature",
                    "feature": "nearest-neighbor",
                    "inputs": ["tracks"],
                    "params": {"no_such_field": {"step": "speed"}},
                },
            ]
        },
        "params.no_such_field",
    )
    assert "no_such_field" in problem.message


def test_an_artifact_reference_that_would_resolve_by_glob_is_refused() -> None:
    """A wildcard names a run root's contents, not one artifact.

    The producer's run directory holds one per-entry output parquet per sequence
    beside its named artifacts, so a glob resolves whichever sorts first and the
    step fits on a per-entry table while reporting success. Refused here because
    it needs no dataset: the author hears it before the producing step has run.
    """
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {"n_templates": 8},
                },
                {
                    "id": "tsne",
                    "type": "feature",
                    "feature": "global-tsne",
                    "inputs": [{"step": "speed"}],
                    "params": {
                        "templates": {"step": "templates", "pattern": "*.parquet"}
                    },
                },
            ]
        },
        "params.templates",
    )
    assert "*.parquet" in problem.message
    assert "sorts first" in problem.message


def test_an_artifact_reference_with_no_pattern_is_admissible() -> None:
    """The declared type names the file, so the recipe does not have to.

    This is the shape that used to validate, plan, run, and read a per-entry
    output. It stays admissible -- what changed is where it resolves to.
    """
    reject_unless_valid(
        Recipe.model_validate(
            {
                "steps": [
                    SPEED_STEP,
                    {
                        "id": "templates",
                        "type": "feature",
                        "feature": "extract-templates",
                        "inputs": [{"step": "speed"}],
                        "params": {"n_templates": 8},
                    },
                    {
                        "id": "tsne",
                        "type": "feature",
                        "feature": "global-tsne",
                        "inputs": [{"step": "speed"}],
                        "params": {"templates": {"step": "templates"}},
                    },
                ]
            }
        )
    )


def test_an_artifact_reference_to_a_step_of_another_feature_is_refused() -> None:
    """A typed artifact names the feature that writes it.

    Several features write a ``model.joblib``, so a reference to the wrong step
    resolves to a file that loads and is read as the wrong model. The author
    hears it before any step has run.
    """
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "kmeans",
                    "type": "feature",
                    "feature": "global-kmeans",
                    "inputs": [{"step": "speed"}],
                    "params": {"model": {"step": "speed", "pattern": "model.joblib"}},
                },
            ]
        },
        "params.model",
    )
    assert problem.step == "kmeans"
    assert "global-kmeans" in problem.message
    assert "speed-angvel" in problem.message


def test_a_pattern_on_an_artifact_field_is_not_a_definition_model_refusal() -> None:
    """The pattern check reads the declared type, whatever the field is called."""
    problems = check_recipe(
        Recipe.model_validate(
            {
                "steps": [
                    SPEED_STEP,
                    {
                        "id": "kmeans",
                        "type": "feature",
                        "feature": "global-kmeans",
                        "inputs": [{"step": "speed"}],
                        "params": {
                            "model": {"step": "speed", "pattern": "model.joblib"}
                        },
                    },
                ]
            }
        )
    )

    assert [problem.where for problem in problems] == ["params.model"]
    assert "takes no pattern" not in problems[0].message


def test_an_artifact_reference_to_a_step_of_its_own_feature_is_admissible() -> None:
    reject_unless_valid(
        Recipe.model_validate(
            {
                "steps": [
                    SPEED_STEP,
                    {
                        "id": "templates",
                        "type": "feature",
                        "feature": "extract-templates",
                        "inputs": [{"step": "speed"}],
                        "params": {"n_templates": 8},
                    },
                    {
                        "id": "fit",
                        "type": "feature",
                        "feature": "global-kmeans",
                        "inputs": [{"step": "speed"}],
                        "params": {"templates": {"step": "templates"}, "k": 2},
                    },
                    {
                        "id": "apply",
                        "type": "feature",
                        "feature": "global-kmeans",
                        "inputs": [{"step": "speed"}],
                        "params": {"model": {"step": "fit"}, "k": 2},
                    },
                ]
            }
        )
    )


def test_templates_and_model_together_are_refused() -> None:
    """``GlobalModelParams`` allows exactly one source, and validation asks it."""
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {"n_templates": 4},
                },
                {
                    "id": "tsne",
                    "type": "feature",
                    "feature": "global-tsne",
                    "inputs": [{"step": "speed"}],
                    "params": {
                        "templates": {
                            "step": "templates",
                            "pattern": "templates.parquet",
                        },
                        "model": {
                            "feature": "global-tsne",
                            "run_id": "0.1-aaaaaaaaaa",
                            "load": {"kind": "joblib"},
                        },
                    },
                },
            ]
        },
        "params",
    )
    assert "Exactly one" in problem.message


@pytest.mark.parametrize(
    ("step", "reported"),
    [
        (
            {
                "id": "a",
                "type": "feature",
                "feature": "speed-angvel",
                "params": {"overwrite": True},
            },
            "a graph step may not overwrite",
        ),
        (
            {
                "id": "a",
                "type": "op",
                "kind": "trex",
                "params": {"detect_type": "background_subtraction", "overwrite": True},
            },
            "a graph step may not overwrite",
        ),
    ],
    ids=["feature", "op"],
)
def test_overwrite_in_params_is_refused(step: Document, reported: str) -> None:
    """Refused on presence, and refused once.

    It mutates content under a stable address, so a downstream reader gets a
    mixed read its own ``run_id`` records nothing about. ``overwrite: false`` in
    a file is an author expecting the key to mean something, so the refusal does
    not read the value -- and the params model is asked about everything else
    with the key removed, so the answer is not doubled by "extra inputs are not
    permitted" on a feature that has no such field.
    """
    problems = _problems({"steps": [step]})
    assert [problem.where for problem in problems] == ["params.overwrite"]
    assert reported in problems[0].message


def test_extract_frames_is_excluded_by_ownership() -> None:
    """Not a capability gap: mosaic-api owns its lifecycle and its identifier."""
    problem = _at(
        {
            "steps": [
                {
                    "id": "a",
                    "type": "op",
                    "kind": "extract-frames",
                    "params": {"method": "uniform", "n_frames": 3},
                }
            ]
        },
        "kind",
    )
    assert "mosaic-api" in problem.message


def test_an_op_may_not_be_wired_into_a_feature_s_inputs() -> None:
    """What a feature reads from a tracker is its tracks variant, not its run."""
    problem = _at(
        {
            "steps": [
                {
                    "id": "trex",
                    "type": "op",
                    "kind": "trex",
                    "params": {"detect_type": "background_subtraction"},
                },
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": [{"step": "trex"}],
                },
            ]
        },
        "inputs",
    )
    assert 'beside "inputs"' in problem.message
    assert '"tracks": {"step": "<id of the trex step>"}' in problem.message


def test_a_tracks_reference_must_name_a_step_that_writes_tracks() -> None:
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "stack",
                    "type": "feature",
                    "feature": "temporal-stack",
                    "inputs": [{"step": "speed"}],
                    "tracks": {"step": "speed"},
                },
            ]
        },
        "tracks",
    )
    assert "writes no tracks variant" in problem.message


def test_a_join_of_mismatched_entity_granularity_is_refused() -> None:
    """The refusal that matters, and the one nothing else would ever report.

    Two inputs at different entity levels share no identity column, so merging
    them on ``frame`` alone pairs every row of one with every row of the other.
    It raises nothing and produces a plausible table.
    """
    problem = _at(
        {
            "steps": [
                SPEED_STEP,
                {
                    "id": "pairs",
                    "type": "feature",
                    "feature": "pair-egocentric",
                    "inputs": ["tracks"],
                },
                {
                    "id": "scaler",
                    "type": "feature",
                    "feature": "global-scaler",
                    "inputs": [{"step": "speed"}, {"step": "pairs"}],
                    "params": {
                        "templates": {"feature": "extract-templates", "run_id": None}
                    },
                },
            ]
        },
        "inputs",
    )
    assert "different entity levels" in problem.message


def test_a_fault_is_reported_once_rather_than_cascading() -> None:
    """A step below a broken one restates nothing: fix the upstream first."""
    problems = _problems(
        {
            "steps": [
                {"id": "bad", "type": "feature", "feature": "no-such-feature"},
                {
                    "id": "below",
                    "type": "feature",
                    "feature": "temporal-stack",
                    "inputs": [{"step": "bad"}],
                },
            ]
        }
    )
    assert [problem.step for problem in problems] == ["bad"]


def test_every_problem_is_reported_rather_than_the_first() -> None:
    """An author fixing a recipe wants the list, not one round trip per fault."""
    problems = _problems(
        {
            "steps": [
                {"id": "one", "type": "feature", "feature": "no-such-feature"},
                {"id": "two", "type": "op", "kind": "no-such-op"},
            ]
        }
    )
    assert {problem.step for problem in problems} == {"one", "two"}


def test_reject_unless_valid_carries_every_problem_on_the_exception() -> None:
    recipe = Recipe.model_validate(
        {
            "steps": [
                {"id": "one", "type": "feature", "feature": "no-such-feature"},
                {"id": "two", "type": "op", "kind": "no-such-op"},
            ]
        }
    )
    with pytest.raises(RecipeInvalid) as raised:
        reject_unless_valid(recipe)
    assert len(raised.value.problems) == 2
    assert "no-such-feature" in str(raised.value)
    assert "no-such-op" in str(raised.value)


def test_an_ordering_edge_from_a_media_writer_is_permitted() -> None:
    """``transcode -> trex`` is the ordinary shape, and it is admissible now.

    It was the one hazard here that produced a wrong answer rather than waste:
    a tracker's identity has no term for the media it read, so re-transcoding
    left every run below it reading as complete over different pixels. A bridged
    tracks row now records what media it consumed and the inventory compares it,
    so such a graph reads as drifted rather than as done.
    """
    reject_unless_valid(
        Recipe.model_validate(
            {
                "steps": [
                    {
                        "id": "transcode",
                        "type": "op",
                        "kind": "transcode",
                        "params": {"target": "analysis"},
                    },
                    {
                        "id": "trex",
                        "type": "op",
                        "kind": "trex",
                        "params": {"detect_type": "background_subtraction"},
                        "after": ["transcode"],
                    },
                ]
            }
        )
    )


_CROP_STEP: Document = {
    "id": "pre",
    "type": "op",
    "kind": "preprocess",
    "params": {"steps": [{"step": "crop", "x": 0, "y": 0, "width": 32, "height": 24}]},
}


def test_a_media_reference_to_a_preprocess_step_validates() -> None:
    """A tracker names a variant by the step that writes it, with no ``after``."""
    assert (
        _problems(
            {
                "steps": [
                    _CROP_STEP,
                    {
                        "id": "sleap",
                        "type": "op",
                        "kind": "sleap",
                        "params": {
                            "model_paths": ["models/sleap/run"],
                            "media": {"step": "pre"},
                        },
                    },
                ]
            }
        )
        == ()
    )


@pytest.mark.parametrize("writer", ["transcode", "export-joined", "trex"])
def test_a_media_reference_must_name_a_preprocess_step(writer: str) -> None:
    """Only a preprocess run id names a variant that a consumer can read.

    A transcode writes media too, but its run id does not address a file that a
    ``media`` field can resolve. The reference is refused at the step and field
    that contain it.
    """
    problem = _at(
        {
            "steps": [
                {"id": "upstream", "type": "op", "kind": writer},
                {
                    "id": "sleap",
                    "type": "op",
                    "kind": "sleap",
                    "params": {
                        "model_paths": ["models/sleap/run"],
                        "media": {"step": "upstream"},
                    },
                },
            ]
        },
        "params.media",
    )

    assert problem.step == "sleap"
    assert f"runs {writer!r}" in problem.message
    assert "preprocess" in problem.message


def test_a_preprocess_step_may_read_another_preprocess_step() -> None:
    """A chained variant names its upstream variant the same way a tracker does."""
    assert (
        _problems(
            {
                "steps": [
                    _CROP_STEP,
                    {
                        "id": "gray",
                        "type": "op",
                        "kind": "preprocess",
                        "params": {
                            "steps": [{"step": "grayscale"}],
                            "media": {"step": "pre"},
                        },
                    },
                ]
            }
        )
        == ()
    )


def test_a_field_the_params_model_refuses_is_reported_at_that_field() -> None:
    problem = _at(
        {
            "steps": [
                {
                    "id": "tsne",
                    "type": "feature",
                    "feature": "global-tsne",
                    "inputs": [{"step": "speed"}],
                    "params": {"perplexity": "x"},
                },
                SPEED_STEP,
            ]
        },
        "params.perplexity",
    )
    assert problem.step == "tsne"


def test_a_missing_optional_dependency_is_a_problem_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construction raises ImportError for a package outside the prerequisites."""

    def _unavailable(_spec: object, **_: object) -> NoReturn:
        raise ImportError("lightning-action is required")

    monkeypatch.setattr(validate_module, "build_step_feature", _unavailable)
    problem = _at({"steps": [SPEED_STEP]}, "feature")

    assert problem.step == "speed"
    assert "not installed" in problem.message


# --- labels references ----------------------------------------------------------


def _labels_recipe(*steps: Document) -> Document:
    """Two label conversions, the speed step, and *steps*."""
    return {
        "schema_version": 1,
        "name": "labels",
        "steps": [
            {
                "id": "labels",
                "type": "op",
                "kind": "convert-labels",
                "params": {"source_format": "calms21_npy"},
            },
            {
                "id": "swapped",
                "type": "op",
                "kind": "convert-labels",
                "params": {
                    "source_format": "calms21_npy",
                    "params": {"resident_id": 1, "intruder_id": 0},
                },
            },
            SPEED_STEP,
            *steps,
        ],
    }


def _labeled(step_id: str, labels: str) -> Document:
    return {
        "id": step_id,
        "type": "feature",
        "feature": "extract-labeled-templates",
        "inputs": [{"step": "speed"}],
        "params": {"labels": {"step": labels}, "n_total": 10},
    }


def test_a_labels_reference_must_name_a_labels_writer() -> None:
    problem = _at(_labels_recipe(_labeled("labeled", "speed")), "params.labels")

    assert problem.step == "labeled"
    assert "writes no labels variant" in problem.message


def test_a_labels_reference_to_a_convert_labels_step_validates() -> None:
    assert _problems(_labels_recipe(_labeled("labeled", "labels"))) == ()


TEMPLATE_STEPS: dict[str, Document] = {
    "extract-templates": {
        "id": "templates",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed"}],
        "params": {"n_templates": 8},
    },
    "extract-labeled-templates": _labeled("templates", "labels"),
}


@pytest.mark.parametrize("template", sorted(TEMPLATE_STEPS))
@pytest.mark.parametrize(
    "inputs",
    [[{"step": "templates"}], [{"step": "templates"}, {"step": "speed"}]],
    ids=["alone", "beside-another-input"],
)
def test_reading_a_template_step_through_inputs_is_refused(
    template: str, inputs: list[Document]
) -> None:
    """A template step writes only its sample, and its table for each entry is empty.

    The problem names the inputs of the template step, and is raised even when
    another input meets the reader's requirements. It is the reader's only
    problem, because the columns that an empty input lacks would restate it.
    """
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": inputs,
        "params": {"templates": {"step": "templates"}, "k": 2},
    }
    recipe = _labels_recipe(TEMPLATE_STEPS[template], kmeans)

    refused = [problem for problem in _problems(recipe) if problem.step == "kmeans"]

    assert len(refused) == 1
    assert "writes only its sample" in refused[0].message
    assert refused[0].where == "inputs"
    assert f"'templates' runs {template}" in refused[0].message
    assert "Read its inputs (speed) here" in refused[0].message


def test_a_reader_of_the_template_step_s_inputs_validates() -> None:
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": "templates"}, "k": 2},
    }

    assert _problems(_labels_recipe(TEMPLATE_STEPS["extract-templates"], kmeans)) == ()


def _tsne_step(params: Document, *, step_id: str = "tsne") -> Document:
    return {
        "id": step_id,
        "type": "feature",
        "feature": "global-tsne",
        "inputs": [{"step": "speed"}],
        "params": params,
    }


def _unmapped_recipe(reader: Document, *, map_rows: bool = False) -> Document:
    """A template step, a ``global-tsne`` step over it, and one reader."""
    params: Document = {
        "templates": {"step": "templates"},
        "perplexity": 5,
        "map_rows": map_rows,
    }
    return _labels_recipe(
        TEMPLATE_STEPS["extract-templates"], _tsne_step(params), reader
    )


def _reading_tsne(inputs: list[Document]) -> Document:
    return {
        "id": "reader",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": inputs,
        "params": {"n_templates": 4, "columns": ["tsne_x"]},
    }


@pytest.mark.parametrize(
    "inputs",
    [[{"step": "tsne"}], [{"step": "tsne"}, {"step": "speed"}]],
    ids=["alone", "beside-another-input"],
)
def test_reading_an_unmapped_step_through_inputs_is_refused(
    inputs: list[Document],
) -> None:
    """One problem names both remedies, and none restates it as a missing column.

    The step's params hold a step reference, which no dataset resolves here, and
    ``map_rows`` is read as the step writes it.
    """
    problems = _problems(_unmapped_recipe(_reading_tsne(inputs)))

    (refused,) = problems
    assert (refused.step, refused.where) == ("reader", "inputs")
    assert "'tsne' runs global-tsne with map_rows false" in refused.message
    assert "Set map_rows to true on 'tsne'" in refused.message
    assert '{"step": "tsne"}' in refused.message
    assert (
        "the perplexity of 'tsne' and the mapping settings meant for the new step"
    ) in refused.message
    assert "takes neither perplexity nor mapping from the fit" in refused.message


def test_a_reader_of_a_mapped_step_validates() -> None:
    reader = _reading_tsne([{"step": "tsne"}])

    assert _problems(_unmapped_recipe(reader, map_rows=True)) == ()


def test_an_unmapped_step_provides_no_column() -> None:
    reader = _reading_tsne([{"step": "speed"}])
    reader["params"] = {"n_templates": 4}

    columns = resolved_columns(Recipe.model_validate(_unmapped_recipe(reader)))

    assert columns["tsne"].guaranteed == frozenset()
    assert columns["tsne"].possible == frozenset()


@pytest.mark.parametrize(
    ("source", "named"),
    [
        ("tsne", "'tsne' runs global-tsne with map_rows false"),
        ("templates", "'templates' runs extract-templates"),
    ],
)
def test_a_params_field_read_per_entry_is_refused(source: str, named: str) -> None:
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {
            "templates": {"step": "templates"},
            "pair_filter": {"step": source},
            "k": 2,
        },
    }

    (refused,) = _problems(_unmapped_recipe(kmeans))

    assert (refused.step, refused.where) == ("kmeans", "params.pair_filter")
    assert named in refused.message


def test_a_params_field_read_per_entry_of_a_mapped_step_validates() -> None:
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {
            "templates": {"step": "templates"},
            "pair_filter": {"step": "tsne"},
            "k": 2,
        },
    }

    assert _problems(_unmapped_recipe(kmeans, map_rows=True)) == ()


def test_statistics_of_a_column_of_an_unmapped_step_are_refused() -> None:
    """One problem at the input, and none at the label column it does not have."""
    statistics: Document = {
        "id": "statistics",
        "type": "feature",
        "feature": "label-statistics",
        "inputs": [{"step": "tsne"}],
        "params": {"labels": {"column": "tsne_x"}},
    }

    (refused,) = _problems(_unmapped_recipe(statistics))

    assert (refused.step, refused.where) == ("statistics", "inputs")
    assert "'tsne' runs global-tsne with map_rows false" in refused.message
    assert _problems(_unmapped_recipe(statistics, map_rows=True)) == ()


def test_a_model_reference_to_an_unmapped_step_validates() -> None:
    """``model`` and ``templates`` read a file of the run, not its rows."""
    mapper = _tsne_step({"model": {"step": "tsne"}, "perplexity": 5}, step_id="map")

    assert _problems(_unmapped_recipe(mapper)) == ()


def test_one_step_may_reference_one_labels_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run reads one labels variant, so two labels fields must name one step.

    No registered feature declares two labels fields, so the site rule is
    stood in for: every field of the step reads as a labels site.
    """

    def every_field_is_a_labels_site(*_: str) -> str:
        return "labels"

    monkeypatch.setattr(
        validate_module, "params_reference_site", every_field_is_a_labels_site
    )
    step = _labeled("labeled", "labels")
    params = step["params"]
    assert isinstance(params, dict)
    params["other_labels"] = {"step": "swapped"}
    recipe = Recipe.model_validate(_labels_recipe())
    walk = validate_module._walked(recipe, None)  # pyright: ignore[reportPrivateUsage]
    checked = Recipe.model_validate(_labels_recipe(step)).step("labeled")

    found = validate_module._labels_reference_problems(  # pyright: ignore[reportPrivateUsage]
        checked, "extract-labeled-templates", "feature", walk
    )

    assert [problem.where for problem in found] == ["params.other_labels"]
    assert "one run reads one labels variant" in found[0].message


def test_two_steps_differing_only_in_their_labels_step_are_two_runs() -> None:
    recipe = Recipe.model_validate(
        _labels_recipe(_labeled("first", "labels"), _labeled("second", "swapped"))
    )
    walk = validate_module._walked(recipe, None)  # pyright: ignore[reportPrivateUsage]

    assert walk.resolved["labels"].labels_kind == "behavior"
    assert walk.resolved["labels"].labels_variant != (
        walk.resolved["swapped"].labels_variant
    )
    assert walk.resolved["first"].run_id != walk.resolved["second"].run_id


# --- label controls on a labels reference -------------------------------------


def _controlled(step_id: str, labels: Document) -> Document:
    return {**_labeled(step_id, "labels"), "params": {"labels": labels, "n_total": 10}}


def test_a_labels_reference_may_carry_remap_and_mask() -> None:
    reference: Document = {"step": "labels", "remap": {"2": 0}, "mask": [3]}

    assert _problems(_labels_recipe(_controlled("labeled", reference))) == ()


def test_a_labels_reference_may_carry_a_behavior() -> None:
    reference: Document = {"step": "labels", "behavior": "attack", "mask": [3]}

    assert _problems(_labels_recipe(_controlled("labeled", reference))) == ()


def test_a_behavior_at_a_field_that_is_not_a_labels_field_is_refused() -> None:
    templates = TEMPLATE_STEPS["extract-templates"]
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": "templates", "behavior": "attack"}, "k": 2},
    }

    problem = _at(_labels_recipe(templates, kmeans), "params.templates")

    assert problem.step == "kmeans"
    assert "behavior" in problem.message
    assert "labels" in problem.message


def test_a_behavior_on_the_predictions_of_label_predictions_is_refused() -> None:
    predictions: Document = {
        "id": "read",
        "type": "feature",
        "feature": "label-predictions",
        "inputs": [{"step": "speed"}],
        "params": {"predictions": {"step": "labels", "behavior": "attack"}},
    }

    problem = _at(_labels_recipe(predictions), "params.predictions")

    assert problem.step == "read"
    assert "behavior" in problem.message


def test_a_behavior_on_the_labels_of_label_statistics_is_refused() -> None:
    statistics: Document = {
        "id": "statistics",
        "type": "feature",
        "feature": "label-statistics",
        "inputs": [{"step": "speed"}],
        "params": {"labels": {"step": "labels", "behavior": "attack"}},
    }

    problem = _at(_labels_recipe(statistics), "params")

    assert problem.step == "statistics"
    assert "label-statistics: labels.behavior is 'attack'" in problem.message


def test_a_mask_at_a_field_that_is_not_a_labels_field_is_refused() -> None:
    templates = TEMPLATE_STEPS["extract-templates"]
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": "templates", "mask": [1]}, "k": 2},
    }

    problem = _at(_labels_recipe(templates, kmeans), "params.templates")

    assert problem.step == "kmeans"
    assert "mask" in problem.message
    assert "labels" in problem.message


def test_a_remap_at_a_field_that_is_not_a_labels_field_is_refused() -> None:
    templates = TEMPLATE_STEPS["extract-templates"]
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": "templates", "remap": {"1": 0}}, "k": 2},
    }

    problem = _at(_labels_recipe(templates, kmeans), "params.templates")

    assert "remap" in problem.message


@pytest.mark.parametrize(
    "control", [{"remap": {"1": 0}}, {"mask": [1]}, {"behavior": "attack"}]
)
def test_an_inputs_item_cannot_carry_label_controls(control: Document) -> None:
    kmeans: Document = {
        "id": "kmeans",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed", **control}],
        "params": {"k": 2},
    }

    with pytest.raises(ValueError, match="remap|mask|behavior"):
        _ = Recipe.model_validate(_labels_recipe(kmeans))


def test_an_empty_behavior_on_a_labels_reference_is_refused() -> None:
    reference: Document = {"step": "labels", "behavior": ""}

    with pytest.raises(ValueError, match="behavior"):
        _ = Recipe.model_validate(_labels_recipe(_controlled("labeled", reference)))


@pytest.mark.parametrize("control", [{"remap": {"-1": 0}}, {"mask": [-1]}])
def test_a_label_control_must_hold_class_ids(control: Document) -> None:
    reference: Document = {"step": "labels", **control}

    with pytest.raises(ValueError, match="valid"):
        _ = Recipe.model_validate(_labels_recipe(_controlled("labeled", reference)))


def test_the_label_control_fields_are_the_keys_a_labels_field_adds() -> None:
    from typing import get_args

    from mosaic.core.pipeline.graph.model import ParamsStepRef, StepRef
    from mosaic.core.pipeline.label_controls import (
        LABEL_CONTROL_FIELDS,
        LabelBehavior,
        LabelMask,
        LabelRemap,
    )
    from mosaic.core.pipeline.types.labels import GroundTruthLabelsSource

    control_types = {
        get_args(LabelRemap)[0],
        get_args(LabelMask)[0],
        get_args(LabelBehavior)[0],
    }
    source_controls = {
        name
        for name, field in GroundTruthLabelsSource.model_fields.items()
        if field.annotation in control_types
    }

    assert set(LABEL_CONTROL_FIELDS) == {"remap", "mask", "behavior"}
    assert set(LABEL_CONTROL_FIELDS) == set(ParamsStepRef.model_fields) - set(
        StepRef.model_fields
    ) - {"cameras"}
    assert set(LABEL_CONTROL_FIELDS) == source_controls


# --- The head of a tune-threshold step ---

_TEMPLATES: Document = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "speed"}],
    "params": {"n_templates": 8},
}
_TEMPLATES_REF: Document = {"step": "templates", "pattern": "templates.parquet"}


def _tuned_head(classifier: Document, **params: object) -> Document:
    """A recipe whose ``tune`` step reads *classifier* and selects a head."""
    return {
        "schema_version": 1,
        "name": "head",
        "steps": [
            SPEED_STEP,
            _TEMPLATES,
            classifier,
            {
                "id": "tune",
                "type": "feature",
                "feature": "tune-threshold",
                "inputs": [{"step": "classifier"}],
                "params": {"default_class": 0, **params},
            },
        ],
    }


_MULTI_HEAD: Document = {
    "id": "classifier",
    "type": "feature",
    "feature": "multi-head-classifier",
    "inputs": [{"step": "speed"}],
    "params": {"templates": _TEMPLATES_REF, "labels": {"kind": "behavior"}},
}
_XGBOOST: Document = {
    "id": "classifier",
    "type": "feature",
    "feature": "xgboost",
    "inputs": [{"step": "speed"}],
    "params": {"templates": _TEMPLATES_REF, "default_class": 0},
}
_SPEED_AS_CLASSIFIER: Document = {**SPEED_STEP, "id": "classifier"}


def test_a_head_whose_probability_the_input_cannot_hold_is_refused() -> None:
    recipe = _tuned_head(_SPEED_AS_CLASSIFIER, head="attack")

    messages = [problem.message for problem in _problems(recipe)]

    assert any(
        message.startswith(
            "needs 'prob_attack', and its merged input from classifier lacks it."
        )
        for message in messages
    )


def test_a_head_category_whose_column_the_input_lacks_is_refused() -> None:
    recipe = _tuned_head(_XGBOOST, head="attack", head_category="alpha")

    problem = _at(recipe, "inputs")

    assert problem.step == "tune"
    assert problem.message.startswith(
        "needs 'category', and its merged input from classifier lacks it."
    )
    assert "multi-head-classifier" in problem.message


def test_a_head_of_a_multi_head_classifier_with_its_category_validates() -> None:
    recipe = _tuned_head(_MULTI_HEAD, head="attack", head_category="alpha")

    # The classifier step itself reports a missing torch on a host without it,
    # as in CI's default job, so only the tune step's problems are checked.
    assert [problem for problem in _problems(recipe) if problem.step == "tune"] == []


def test_a_step_with_no_head_asks_for_no_category() -> None:
    assert _problems(_tuned_head(_XGBOOST)) == ()


# --- a declared join -------------------------------------------------------------


def _joined(step: Document) -> Document:
    """Two summaries and the step *step* over both, which declares a join."""
    return joined_summaries({**step, "id": "joined"}, join=KEEP_AND_DROP)


_AGGREGATE_OF_BOTH: Document = {
    "type": "feature",
    "feature": "individual-aggregate",
    "params": {"columns": ["X_mean", "Y_mean"], "aggs": ["mean"]},
}


def test_a_join_on_a_step_of_two_individual_inputs_validates_clean() -> None:
    assert _problems(_joined(_AGGREGATE_OF_BOTH)) == ()


def test_a_join_on_a_step_of_one_input_is_a_problem_at_the_join() -> None:
    document: Document = {
        "steps": [{**SPEED_STEP, "run": {"join": {"missing": "keep"}}}]
    }

    problem = _at(document, "run.join")

    assert problem.step == "speed"
    assert problem.message == (
        "join declares how later inputs merge onto input 0, and this step has one input"
    )


def test_a_join_on_a_feature_that_stacks_its_inputs_is_a_problem_at_the_join() -> None:
    document = _joined({"type": "feature", "feature": "evaluate-labels"})

    problem = _at(document, "run.join")

    assert problem.message.endswith("feature stacks its inputs instead of merging them")


def test_a_join_on_a_feature_that_joins_on_frame_alone_is_a_problem_at_the_join() -> (
    None
):
    document = _joined({"type": "feature", "feature": "interaction-crop-pipeline"})

    problem = _at(document, "run.join")

    assert problem.message.endswith("feature joins its inputs on frame alone")


_PAIRS_THEN_SPEED: list[Document] = [
    {
        "id": "pairs",
        "type": "feature",
        "feature": "pair-position",
        "inputs": ["tracks"],
    },
    SPEED_STEP,
    {
        "id": "stack",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": "pairs"}, {"step": "speed"}],
    },
]
"""Pair rows, then individual rows, which ``temporal-stack`` widens onto them."""


def _stack_declaring(join: Document | None) -> Document:
    """The recipe of :data:`_PAIRS_THEN_SPEED`, its last step declaring *join*."""
    *before, last = _PAIRS_THEN_SPEED
    stack = last if join is None else {**last, "run": {"join": join}}
    return {"steps": [*before, stack]}


def test_a_step_that_widens_an_individual_input_validates_without_a_join() -> None:
    assert _problems(_stack_declaring(None)) == ()


def test_a_join_at_a_position_that_widens_is_a_problem_at_the_join() -> None:
    document = _stack_declaring({"missing": "keep"})

    problem = _at(document, "run.join")

    assert problem.step == "stack"
    assert "does not widen individual rows onto pair rows" in problem.message
    assert "input 1" in problem.message


def test_two_steps_that_differ_only_in_their_join_are_two_runs() -> None:
    """A step may read an undeclared merge and a declared one of the same inputs."""
    declared: Document = {
        **_AGGREGATE_OF_BOTH,
        "id": "declared",
        "run": {"join": {"missing": "keep"}},
    }
    undeclared: Document = {**_AGGREGATE_OF_BOTH, "id": "undeclared"}
    together: Document = {
        "id": "together",
        "type": "feature",
        "feature": "individual-aggregate",
        "inputs": [{"step": "declared"}, {"step": "undeclared"}],
        "params": {"columns": ["X_mean_mean"], "aggs": ["mean"]},
    }

    messages = [
        problem.message
        for problem in _problems(joined_summaries(declared, undeclared, together))
    ]

    assert not [message for message in messages if "resolve to one run" in message]


# --- the caution where two inputs write one named column -------------------------


def _median_of(step_id: str, column: str, before: int) -> Document:
    """A summary of the tracks that writes ``<column>_median``.

    It keeps the rows before time *before*, so that two summaries of one column
    differ in their params and are two runs.
    """
    return {
        "id": step_id,
        "type": "feature",
        "feature": "individual-aggregate",
        "inputs": ["tracks"],
        "params": {
            "columns": [column],
            "aggs": ["median"],
            "filter_expr": f"time < {before}",
        },
    }


def _reading(column: str, *sources: str, run: Document | None = None) -> Document:
    """A step that averages *column* of the summaries named by *sources*."""
    step: Document = {
        "id": "reader",
        "type": "feature",
        "feature": "individual-aggregate",
        "inputs": [{"step": source} for source in sources],
        "params": {"columns": [column], "aggs": ["mean"]},
    }
    if run is not None:
        step["run"] = run
    return step


def _collision_cautions(document: Document) -> list[str]:
    """The messages of the cautions that name a column that inputs both write."""
    return [
        caution.message
        for caution in validation_report(document).cautions
        if "both write" in caution.message or "all write" in caution.message
    ]


def test_a_step_naming_a_column_that_two_inputs_write_draws_a_caution() -> None:
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _reading("X_median", "first", "second"),
        ]
    }

    report = validation_report(document)

    assert report.valid, report.problems
    (caution,) = report.cautions
    assert caution.step == "reader"
    assert caution.where == "inputs"
    assert caution.message == (
        "columns names X_median, which inputs 0 and 1 both write. "
        "It reads input 0's; input 1's is X_median__1"
    )


def test_the_caution_names_the_first_input_holding_the_column_as_the_one_read() -> None:
    document: Document = {
        "steps": [
            _median_of("other", "Y", 4),
            _median_of("another", "Z", 5),
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _reading("X_median", "other", "another", "first", "second"),
        ]
    }

    assert _collision_cautions(document) == [
        "columns names X_median, which inputs 2 and 3 both write. "
        "It reads input 2's; input 3's is X_median__3"
    ]


def test_the_caution_numbers_each_later_input_that_writes_the_column() -> None:
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _median_of("third", "X", 3),
            _reading("X_median", "first", "second", "third"),
        ]
    }

    assert _collision_cautions(document) == [
        "columns names X_median, which inputs 0, 1 and 2 all write. "
        "It reads input 0's; input 1's is X_median__1 and input 2's is X_median__2"
    ]


def test_a_step_that_stacks_its_inputs_draws_no_caution() -> None:
    """Stacked inputs are runs over disjoint entries, and none is renamed."""
    document: Document = {
        "steps": [
            {**SPEED_STEP, "id": "first", "params": {"smooth_window": 3}},
            {**SPEED_STEP, "id": "second", "params": {"smooth_window": 5}},
            {
                "id": "reader",
                "type": "feature",
                "feature": "evaluate-labels",
                "inputs": [{"step": "first"}, {"step": "second"}],
                "params": {"prediction_column": "speed"},
            },
        ]
    }

    report = validation_report(document)

    assert _collision_cautions(document) == []
    assert not [problem for problem in report.problems if "speed" in problem.message]


def test_a_step_naming_a_column_that_one_input_writes_draws_no_caution() -> None:
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "Y", 2),
            _reading("X_median", "first", "second"),
        ]
    }

    assert _collision_cautions(document) == []


def test_a_step_naming_a_column_that_the_merge_joins_on_draws_no_caution() -> None:
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _reading("id", "first", "second"),
        ]
    }

    assert _collision_cautions(document) == []


def test_a_step_naming_the_numbered_column_draws_no_caution() -> None:
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _reading("X_median__1", "first", "second"),
        ]
    }

    report = validation_report(document)

    assert report.valid, report.problems
    assert _collision_cautions(document) == []


def test_a_step_reading_its_inputs_under_a_declared_join_gets_the_same_caution() -> (
    None
):
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _reading("X_median", "first", "second", run={"join": KEEP_AND_DROP}),
        ]
    }

    assert _collision_cautions(document) == [
        "columns names X_median, which inputs 0 and 1 both write. "
        "It reads input 0's; input 1's is X_median__1"
    ]


def test_the_caution_does_not_make_check_recipe_refuse() -> None:
    document: Document = {
        "steps": [
            _median_of("first", "X", 1),
            _median_of("second", "X", 2),
            _reading("X_median", "first", "second"),
        ]
    }

    assert _problems(document) == ()
    reject_unless_valid(Recipe.model_validate(document))


# --- a series step reads its neighbors through the recording ----------------------


def _series_reader(feature: str, series: str, **run: object) -> Document:
    """A step of *feature* reading ``series`` over the speed of each entry."""
    params: Document = {"series": series}
    if feature == "arhmm":
        params.update({"n_states": 2, "n_iter": 2})
    else:
        params["cols"] = ["speed"]
    return {
        "steps": [
            SPEED_STEP,
            {
                "id": "series",
                "type": "feature",
                "feature": feature,
                "inputs": [{"step": "speed"}],
                "params": params,
                "run": run,
            },
        ]
    }


@pytest.mark.parametrize("feature", ["arhmm", "individual-wavelet"])
def test_overlap_beside_series_recording_is_a_problem_at_the_overlap(
    feature: str,
) -> None:
    document = _series_reader(feature, "recording", overlap_frames=5)

    problem = _at(document, "run.overlap_frames")

    assert problem.step == "series"
    assert problem.message == series_overlap_refusal(feature, 5)


@pytest.mark.parametrize("feature", ["arhmm", "individual-wavelet"])
def test_overlap_under_series_entry_validates_clean(feature: str) -> None:
    document = _series_reader(feature, "entry", overlap_frames=5)

    assert [p for p in _problems(document) if p.where == "run.overlap_frames"] == []


@pytest.mark.parametrize("feature", ["arhmm", "individual-wavelet"])
def test_series_recording_without_overlap_has_no_overlap_problem(feature: str) -> None:
    document = _series_reader(feature, "recording")

    assert [p for p in _problems(document) if p.where == "run.overlap_frames"] == []


SEPARATOR_IN_AN_ID: Document = {"steps": [{**SPEED_STEP, "id": "a@b"}]}


def test_a_step_id_holding_the_camera_separator_is_a_problem_at_the_id() -> None:
    problem = _at(SEPARATOR_IN_AN_ID, "id")

    assert _problems(SEPARATOR_IN_AN_ID) == (problem,)
    assert problem.step == "a@b"
    assert "'a@b'" in problem.message
    assert "per camera" in problem.message


def test_the_recipe_model_reads_a_step_id_holding_the_camera_separator() -> None:
    """A saved recipe with such an id still loads for listing and status."""
    recipe = Recipe.model_validate(SEPARATOR_IN_AN_ID)

    assert [step.id for step in recipe.steps] == ["a@b"]


def _template_step(params: Document) -> Document:
    return {
        "id": "templates",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed"}],
        "params": params,
    }


def _clusters(params: Document, *, feature: str = "global-kmeans") -> Document:
    return {
        "id": "clusters",
        "type": "feature",
        "feature": feature,
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": "templates"}, **params},
    }


def _sampled(template: Document, clusters: Document) -> Document:
    return {"steps": [SPEED_STEP, _template_step(template), clusters]}


@pytest.mark.parametrize(
    ("template", "limit", "field"),
    [
        ({"n_templates": 8}, 8, "n_templates"),
        ({"n_templates": 8, "pool": {"size": 20}}, 20, "pool.size"),
        (
            {"n_templates": 8, "strategy": "farthest_first", "pool": {"size": 20}},
            8,
            "n_templates",
        ),
        (
            {"n_templates": 20, "strategy": "farthest_first", "pool": {"size": 8}},
            8,
            "pool.size",
        ),
    ],
)
def test_k_above_the_rows_of_its_templates_is_refused(
    template: Document, limit: int, field: str
) -> None:
    """A fit needs a template row for each cluster, and the recipe says how many."""
    assert _problems(_sampled(template, _clusters({"k": limit}))) == ()

    problem = _at(_sampled(template, _clusters({"k": limit + 1})), "params.k")

    assert problem.step == "clusters"
    assert f"k={limit + 1}" in problem.message
    assert "'templates'" in problem.message
    assert f"at most {limit} " in problem.message
    assert f"lower k or raise {field}" in problem.message


def test_the_default_k_is_checked_against_the_templates() -> None:
    problem = _at(_sampled({"n_templates": 99}, _clusters({})), "params.k")

    assert "k=100" in problem.message
    assert _problems(_sampled({"n_templates": 100}, _clusters({}))) == ()


def test_the_clusters_of_global_ward_are_not_bounded_by_its_templates() -> None:
    """``n_clusters`` is a maximum, so fewer template rows fit."""
    recipe = _sampled(
        {"n_templates": 8}, _clusters({"n_clusters": 50}, feature="global-ward")
    )

    assert _problems(recipe) == ()


def test_k_of_a_step_that_applies_a_model_is_not_checked() -> None:
    applied: Document = {
        "id": "applied",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "speed"}],
        "params": {"model": {"step": "clusters"}, "k": 1000},
    }
    recipe: Document = {
        "steps": [
            SPEED_STEP,
            _template_step({"n_templates": 8}),
            _clusters({"k": 2}),
            applied,
        ]
    }

    assert _problems(recipe) == ()


def test_k_against_templates_of_a_named_run_is_not_checked() -> None:
    run = {
        "feature": "extract-templates",
        "run_id": "0.5-aaaaaaaaaa",
        "load": {"kind": "parquet"},
    }
    recipe: Document = {"steps": [SPEED_STEP, _clusters({"templates": run})]}

    assert _problems(recipe) == ()


def test_k_against_templates_with_no_known_limit_is_not_checked() -> None:
    scaled: Document = {
        "id": "scaled",
        "type": "feature",
        "feature": "global-scaler",
        "inputs": [{"step": "speed"}],
        "params": {"templates": {"step": "templates"}},
    }
    over_scaled: Document = {
        "steps": [
            SPEED_STEP,
            _template_step({"n_templates": 8}),
            scaled,
            _clusters({"templates": {"step": "scaled"}}),
        ]
    }
    over_labeled = _labels_recipe(_labeled("templates", "labels"), _clusters({}))

    assert _problems(over_scaled) == ()
    assert _problems(over_labeled) == ()


def test_k_is_not_checked_against_another_file_of_the_template_step() -> None:
    other = {"step": "templates", "pattern": "template_provenance.parquet"}
    recipe = _sampled({"n_templates": 8}, _clusters({"templates": other}))

    assert _problems(recipe) == ()


def test_k_is_not_restated_below_a_template_step_that_did_not_check_out() -> None:
    recipe = _sampled({"n_templates": 8, "strategy": "no-such"}, _clusters({}))

    assert [problem.step for problem in _problems(recipe)] == ["templates"]


def test_a_scope_on_an_op_that_takes_none_is_refused_at_scope() -> None:
    step: Document = {**CONVERT_LABELS_STEP, "scope": {"roles": ["train"]}}

    problems = _problems({"steps": [step]})

    assert [(problem.step, problem.where) for problem in problems] == [
        ("labels", "scope")
    ]
    assert "takes no entry scope" in problems[0].message


@pytest.mark.parametrize(
    ("document", "where"),
    [
        ({"steps": [{**SPEED_STEP, "cameras": ["top"]}]}, "cameras"),
        ({"steps": [SPEED_STEP], "cameras": ["top"]}, "cameras"),
    ],
    ids=["step", "recipe"],
)
def test_an_unknown_key_says_a_newer_mosaic_may_have_written_it(
    document: Document, where: str
) -> None:
    with pytest.raises(RecipeInvalid) as refused:
        _ = read_recipe(document)

    (problem,) = refused.value.problems
    assert problem.where == where
    assert problem.message.endswith("a newer mosaic may have written the recipe")
