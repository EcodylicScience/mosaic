"""The one place a scope refusal is raised, and what it tells the caller.

Two of the four cases read the selector rather than the resolved entries. An
unset selector and a selector naming an absent group both resolve to zero
entries and mean opposite things. Unset covers every indexed entry, and empty
covers none.
"""

import inspect

import pytest

import sys

from mosaic.core.pipeline import ops as ops_module
from mosaic.core.pipeline.ops import OPS, ScopeRefused, check_scope_takes, run_op
from mosaic.core.scope import Scope, ScopeCameraRule, camera_scope_refusal
from mosaic.tracking import register_ops
from tests.helpers import names_called_by, resolved_scope


class TestNone:
    def test_an_unset_selector_passes(self) -> None:
        check_scope_takes(
            "train-pose", "none", resolved_scope(Scope()), scope_camera="refuses"
        )

    def test_a_set_selector_is_refused(self) -> None:
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "train-pose",
                "none",
                resolved_scope(Scope(groups=["A"]), ("A", "one")),
                scope_camera="refuses",
            )
        message = str(caught.value)
        assert "train-pose" in message
        assert "Scope()" in message

    def test_a_set_selector_resolving_to_nothing_is_refused(self) -> None:
        """Read from the selector, which is set here while the entries are not."""
        with pytest.raises(ScopeRefused):
            check_scope_takes(
                "train-pose",
                "none",
                resolved_scope(Scope(groups=["absent"])),
                scope_camera="refuses",
            )


class TestAny:
    def test_an_unset_selector_passes(self) -> None:
        check_scope_takes(
            "trex", "any", resolved_scope(Scope()), scope_camera="refuses"
        )

    def test_a_resolution_of_zero_passes(self) -> None:
        """Naming a group that holds nothing runs nothing, which is not an error."""
        check_scope_takes(
            "trex",
            "any",
            resolved_scope(Scope(groups=["absent"])),
            scope_camera="refuses",
        )

    def test_many_entries_pass(self) -> None:
        check_scope_takes(
            "trex",
            "any",
            resolved_scope(Scope(groups=["A"]), ("A", "one"), ("A", "two")),
            scope_camera="refuses",
        )


class TestAtLeastOne:
    def test_an_unset_selector_is_refused(self) -> None:
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "transcode",
                "at-least-one",
                resolved_scope(Scope()),
                scope_camera="refuses",
            )
        message = str(caught.value)
        assert "transcode" in message
        assert "every video" in message
        assert "Scope(entries=" in message

    def test_an_unset_selector_is_refused_even_covering_everything(self) -> None:
        """Decided from the selector, never from how much it resolves to.

        ``Dataset.resolve_scope`` hands an unset selector an empty entry set, so
        a count-only check refuses this today for the wrong reason. Three
        feature-side producers already build a ``ResolvedScope`` holding entries
        under a defaulted unset selector, and a count-only check admits the
        moment one of those shapes reaches here.
        """
        covering_everything = resolved_scope(
            Scope(), ("A", "one"), ("A", "two"), ("B", "one")
        )
        with pytest.raises(ScopeRefused, match="every video"):
            check_scope_takes(
                "transcode", "at-least-one", covering_everything, scope_camera="refuses"
            )

    def test_a_resolution_of_zero_is_refused_and_names_the_selector(self) -> None:
        scope = Scope(groups=["absent"])
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "transcode",
                "at-least-one",
                resolved_scope(scope),
                scope_camera="refuses",
            )
        assert "absent" in str(caught.value)

    def test_one_entry_passes(self) -> None:
        named = Scope(entries=[("A", "one")])
        check_scope_takes(
            "transcode",
            "at-least-one",
            resolved_scope(named, ("A", "one")),
            scope_camera="refuses",
        )


class TestExactlyOne:
    def test_one_entry_passes(self) -> None:
        named = Scope(entries=[("A", "one")])
        check_scope_takes(
            "export-store",
            "exactly-one",
            resolved_scope(named, ("A", "one")),
            scope_camera="narrows",
        )

    def test_more_than_one_is_refused_and_lists_them(self) -> None:
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "export-store",
                "exactly-one",
                resolved_scope(Scope(groups=["A"]), ("A", "one"), ("A", "two")),
                scope_camera="narrows",
            )
        message = str(caught.value)
        assert "2" in message
        assert "A" in message and "one" in message and "two" in message

    def test_an_unset_selector_is_refused(self) -> None:
        with pytest.raises(ScopeRefused, match="every imgstore"):
            check_scope_takes(
                "export-store",
                "exactly-one",
                resolved_scope(Scope()),
                scope_camera="narrows",
            )

    def test_an_unset_selector_is_refused_even_covering_everything(self) -> None:
        """The companion to ``at-least-one``'s, for the same reason."""
        covering_everything = resolved_scope(Scope(), ("A", "one"), ("B", "one"))
        with pytest.raises(ScopeRefused, match="every imgstore"):
            check_scope_takes(
                "export-store",
                "exactly-one",
                covering_everything,
                scope_camera="narrows",
            )

    def test_the_unscoped_refusal_offers_only_the_single_entry_form(self) -> None:
        """A group selector resolves to several, which the count branch refuses."""
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "export-store",
                "exactly-one",
                resolved_scope(Scope()),
                scope_camera="narrows",
            )
        assert "Scope(groups=" not in str(caught.value)

    def test_a_resolution_of_zero_is_refused(self) -> None:
        with pytest.raises(ScopeRefused, match="matches no entry"):
            check_scope_takes(
                "export-store",
                "exactly-one",
                resolved_scope(Scope(groups=["absent"])),
                scope_camera="narrows",
            )


class TestEachRefusalSaysItsOwnReason:
    """Five refusals, five messages, and none of them borrows another's."""

    def test_the_unscoped_refusal_does_not_report_an_empty_match(self) -> None:
        """Read against a selector that resolved to entries, which bites."""
        covering_everything = resolved_scope(Scope(), ("A", "one"), ("B", "one"))
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "transcode", "at-least-one", covering_everything, scope_camera="refuses"
            )
        assert "matches no entry" not in str(caught.value)

    def test_the_empty_refusal_does_not_report_an_unscoped_run(self) -> None:
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "transcode",
                "at-least-one",
                resolved_scope(Scope(groups=["absent"])),
                scope_camera="refuses",
            )
        message = str(caught.value)
        assert "matches no entry" in message
        assert "every video" not in message

    def test_an_empty_entry_list_reports_neither_of_the_other_two(self) -> None:
        """Naming zero entries read no index, and there are no names to check."""
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "transcode",
                "at-least-one",
                resolved_scope(Scope(entries=[])),
                scope_camera="refuses",
            )
        message = str(caught.value)
        assert "empty entry list" in message
        assert "matches no entry" not in message
        assert "every video" not in message

    def test_the_too_many_refusal_reports_the_count_and_the_entries(self) -> None:
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "export-store",
                "exactly-one",
                resolved_scope(Scope(groups=["A"]), ("A", "one"), ("A", "two")),
                scope_camera="narrows",
            )
        message = str(caught.value)
        assert "resolves 2" in message
        assert "matches no entry" not in message

    def test_the_scope_free_refusal_names_no_arity(self) -> None:
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes(
                "train-pose",
                "none",
                resolved_scope(Scope(groups=["A"])),
                scope_camera="refuses",
            )
        message = str(caught.value)
        assert "matches no entry" not in message
        assert "every video" not in message


class TestRunOpRefusesAScope:
    """``run_op`` resolves a scope and refuses one the op does not accept.

    The one place a scope is refused, and the choke point every execution
    passes through. The library entry points, ``mosaic run --kind``,
    ``mosaic track`` and a graph step all start an op here. An op that checked
    its own scope would be a second copy of a rule that has to answer the same
    way for all twenty-five.
    """

    def test_run_op_takes_a_scope_keyword(self) -> None:
        parameter = inspect.signature(run_op).parameters.get("scope")
        assert parameter is not None
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None

    def test_run_op_resolves_the_scope_and_checks_it(self) -> None:
        """Read out of the source, where a mock cannot hide a missing call."""
        called = names_called_by(ops_module, "run_op")
        assert "resolve_op_scope" in called
        assert "check_scope_takes" in called
        assert "resolve_scope" in names_called_by(ops_module, "resolve_op_scope")

    def test_no_op_body_checks_its_own_scope(self) -> None:
        """One rule, in one place. An op accepts the scope it is handed."""
        register_ops()
        assert len(OPS) == 31, "every op is registered; none is skipped below"
        checking = {
            kind
            for kind, op in OPS.items()
            if "check_scope_takes" in names_called_by(sys.modules[op.__module__], "run")
        }
        assert checking == set()


class TestCamera:
    """A camera-addressed selector is refused unless the op narrows on it."""

    SELECTOR = Scope(entries=[("A", "one", "cam0")])

    def test_an_op_that_refuses_gets_the_shared_sentence(self) -> None:
        resolved = resolved_scope(self.SELECTOR, ("A", "one"))
        with pytest.raises(ScopeRefused) as caught:
            check_scope_takes("preprocess", "any", resolved, scope_camera="refuses")
        assert str(caught.value) == camera_scope_refusal(
            "preprocess", self.SELECTOR, "refuses"
        )

    def test_an_op_that_takes_no_scope_says_so_first(self) -> None:
        """Naming the entry without its camera would be refused as well."""
        resolved = resolved_scope(self.SELECTOR, ("A", "one"))
        with pytest.raises(ScopeRefused, match="takes no entry scope"):
            check_scope_takes("train-pose", "none", resolved, scope_camera="refuses")

    def test_an_op_that_narrows_takes_it(self) -> None:
        resolved = resolved_scope(self.SELECTOR, ("A", "one"))
        check_scope_takes(
            "export-store", "exactly-one", resolved, scope_camera="narrows"
        )

    @pytest.mark.parametrize("scope_camera", ["refuses", "narrows"])
    def test_a_pair_selector_passes(self, scope_camera: ScopeCameraRule) -> None:
        resolved = resolved_scope(Scope(entries=[("A", "one")]), ("A", "one"))
        check_scope_takes(
            "export-store", "exactly-one", resolved, scope_camera=scope_camera
        )


class TestPerEntry:
    """An op whose each entry's output depends on that entry alone says so."""

    def test_the_trackers_the_inference_ops_and_frame_extraction_are_per_entry(
        self,
    ) -> None:
        from mosaic.tracking.frame_extraction.dataset_runs import ExtractFramesOp
        from mosaic.tracking.ops.infer import (
            InferLocalizerOp,
            InferPointsOp,
            InferPoseOp,
        )
        from mosaic.tracking.ops.litpose import LitposeOp
        from mosaic.tracking.ops.sleap import SleapOp
        from mosaic.tracking.ops.trex import TrexOp
        from mosaic.tracking.ops.ultralytics import UltralyticsOp

        register_ops()
        expected = {
            op.kind
            for op in (
                TrexOp,
                SleapOp,
                UltralyticsOp,
                LitposeOp,
                InferPoseOp,
                InferPointsOp,
                InferLocalizerOp,
                ExtractFramesOp,
            )
        }

        per_entry = {kind for kind, op in OPS.items() if op.per_entry}

        assert expected <= OPS.keys()
        assert per_entry == expected
