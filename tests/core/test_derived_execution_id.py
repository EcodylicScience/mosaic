"""``derived_execution_id``: the id of an attempt that a base names, minted anywhere.

The commit run-log of a batch is ``derived_execution_id(batch, "commit", 1)``, so a
process that resumes the commit and a reader that looks for its run-log must mint the
same id. The expected strings below are the ones mosaic-queue's own derivation gives
for the same inputs: a base that starts with a ULID keeps its ten time characters, and
a base that does not, such as a Slurm array job id, gets ten zeros.
"""

from __future__ import annotations

import pytest

from mosaic.runlog import derived_execution_id, new_execution_id

_CROCKFORD = set("0123456789ABCDEFGHJKMNPQRSTVWXYZ")


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("01K8STEP000000000000000001", "01K8STEP004FQCG54J02E9YVWD"),
        ("01J0000000000000000000000A", "01J0000000455HW7J4EXQB2ZXC"),
        ("01KC4MZ8Q2R7TBN5XW3VHYD6FE", "01KC4MZ8Q2BS01HBHTKR79Z7Z5"),
    ],
)
def test_a_ulid_base_keeps_its_time_characters(base: str, expected: str) -> None:
    derived = derived_execution_id(base, "commit", 1)

    assert derived == expected
    assert derived[:10] == base[:10]


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("01K8STEP000000000000000001.w1", "01K8STEP001H978GGCEWVGZR5Q"),
        ("01J0000000000000000000000A.w1", "01J00000009F7TRKYAWQZVWYNR"),
        ("01KC4MZ8Q2R7TBN5XW3VHYD6FE.w1", "01KC4MZ8Q23FV8GEZPBFVEA1V1"),
    ],
)
def test_a_work_round_of_a_ulid_keeps_the_time_of_its_step(
    base: str, expected: str
) -> None:
    assert derived_execution_id(base, "commit", 1) == expected


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("8812345", "0000000000QQJHV3XQ56H3F0TQ"),
        ("array-77", "0000000000DBKPX0V3YZ8DGAW9"),
        ("8000000000", "000000000040TBHDVPB0X2WHJ3"),
        ("ZZZZZZZZZZ", "000000000013DPTX9XQ4ECE16Q"),
    ],
)
def test_a_base_that_is_no_ulid_gets_the_zero_prefix(base: str, expected: str) -> None:
    """A Slurm array job id, a name, a base too short, and ten characters that no ULID starts with."""
    assert derived_execution_id(base, "commit", 1) == expected


def test_the_id_is_a_ulid_by_shape_and_is_stable() -> None:
    base = new_execution_id()

    first = derived_execution_id(base, "commit", 1)

    assert len(first) == 26
    assert set(first) <= _CROCKFORD
    assert first == derived_execution_id(base, "commit", 1)
    assert first != base


def test_the_purpose_and_the_number_name_the_id() -> None:
    base = "01K8STEP000000000000000001"

    ids = {
        derived_execution_id(base, "commit", 1),
        derived_execution_id(base, "commit", 2),
        derived_execution_id(base, "work", 1),
        derived_execution_id(base, "probe", 1),
    }

    assert len(ids) == 4
